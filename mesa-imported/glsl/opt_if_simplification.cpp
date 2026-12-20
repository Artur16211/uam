/*
 * Copyright © 2010 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/**
 * \file opt_if_simplification.cpp
 *
 * Moves constant branches of if statements out to the surrounding
 * instruction stream, and inverts if conditionals to avoid empty
 * "then" blocks.
 */

#include "ir.h"
#include <math.h>

namespace {

class ir_if_simplification_visitor : public ir_hierarchical_visitor {
public:
   ir_if_simplification_visitor()
   {
      this->made_progress = false;
   }

   ir_visitor_status visit_leave(ir_if *);
   ir_visitor_status visit_enter(ir_assignment *);

   bool made_progress;
};

} /* unnamed namespace */

/* We only care about the top level "if" instructions, so don't
 * descend into expressions.
 */
ir_visitor_status
ir_if_simplification_visitor::visit_enter(ir_assignment *ir)
{
   (void) ir;
   return visit_continue_with_parent;
}

bool
do_if_simplification(exec_list *instructions)
{
   ir_if_simplification_visitor v;

   v.run(instructions);
   return v.made_progress;
}


// the single unconditional assignment of a branch, or NULL
static ir_assignment *
single_assignment(exec_list *list)
{
   if (list->is_empty() || !list->get_head_raw()->next || list->get_head_raw()->next->next)
      return NULL;
   ir_assignment *a = ((ir_instruction *)list->get_head_raw())->as_assignment();
   if (!a || a->condition)
      return NULL;
   return a;
}

// 1 for the "true" constant of a bool conversion to this type, 0 for "false", -1 for int -1 (true of -b2i), -2 else
static int
bool_constant_kind(ir_constant *c)
{
   if (!c || (!c->type->is_scalar() && !c->type->is_vector()))
      return -2;
   int kind = -2;
   for (unsigned i = 0; i < c->type->components(); i++) {
      int k;
      switch (c->type->base_type) {
      case GLSL_TYPE_FLOAT:
         k = c->value.f[i] == 1.0f ? 1 : (c->value.f[i] == 0.0f && !signbit(c->value.f[i])) ? 0 : -2;
         break;
      case GLSL_TYPE_INT:
         k = c->value.i[i] == 1 ? 1 : c->value.i[i] == 0 ? 0 : c->value.i[i] == -1 ? -1 : -2;
         break;
      case GLSL_TYPE_UINT:
         k = c->value.u[i] == 1 ? 1 : c->value.u[i] == 0 ? 0 : -2;
         break;
      default:
         return -2;
      }
      if (i && k != kind)
         return -2;
      kind = k;
   }
   return kind;
}

static bool
try_bool_select(ir_if *ir)
{
   ir_assignment *t = single_assignment(&ir->then_instructions);
   ir_assignment *e = single_assignment(&ir->else_instructions);
   if (!t || !e || t->write_mask != e->write_mask || !ir->condition->type->is_scalar() ||
       !t->lhs->equals(e->lhs))
      return false;
   ir_constant *ct = t->rhs->as_constant(), *ce = e->rhs->as_constant();
   if (!ct || !ce || ct->type != ce->type)
      return false;
   const int kt = bool_constant_kind(ct), ke = bool_constant_kind(ce);
   bool invert;
   if (kt == 0 && ke != 0 && ke != -2)
      invert = true;
   else if (ke == 0 && kt != 0 && kt != -2)
      invert = false;
   else
      return false;
   const int kind = invert ? ke : kt;
   void *mem = ralloc_parent(ir);
   const glsl_type *type = ct->type;
   ir_rvalue *cond = ir->condition;
   if (invert)
      cond = new(mem) ir_expression(ir_unop_logic_not, cond);
   ir_rvalue *v;
   if (type->base_type == GLSL_TYPE_FLOAT)
      v = new(mem) ir_expression(ir_unop_b2f, glsl_type::float_type, cond);
   else
      v = new(mem) ir_expression(ir_unop_b2i, glsl_type::int_type, cond);
   if (kind == -1)
      v = new(mem) ir_expression(ir_unop_neg, glsl_type::int_type, v);
   if (type->base_type == GLSL_TYPE_UINT)
      v = new(mem) ir_expression(ir_unop_i2u, glsl_type::uint_type, v);
   if (type->is_vector())
      v = new(mem) ir_swizzle(v, 0, 0, 0, 0, type->vector_elements);
   ir->insert_before(new(mem) ir_assignment(t->lhs, v, NULL, t->write_mask));
   ir->remove();
   return true;
}

ir_visitor_status
ir_if_simplification_visitor::visit_leave(ir_if *ir)
{
   /* If the if statement has nothing on either side, remove it. */
   if (ir->then_instructions.is_empty() &&
       ir->else_instructions.is_empty()) {
      ir->remove();
      this->made_progress = true;
      return visit_continue;
   }

   /* FINISHME: Ideally there would be a way to note that the condition results
    * FINISHME: in a constant before processing both of the other subtrees.
    * FINISHME: This can probably be done with some flags, but it would take
    * FINISHME: some work to get right.
    */
   ir_constant *condition_constant =
      ir->condition->constant_expression_value(ralloc_parent(ir));
   if (condition_constant) {
      /* Move the contents of the one branch of the conditional
       * that matters out.
       */
      if (condition_constant->value.b[0]) {
         ir->insert_before(&ir->then_instructions);
      } else {
         ir->insert_before(&ir->else_instructions);
      }
      ir->remove();
      this->made_progress = true;
      return visit_continue;
   }

   /* uam: turn
    *
    *     if (cond) x = A; else x = B;
    *
    * with A and B the constants true and false of a conversion from bool (1.0 and 0.0, 1 and 0, or -1 and 0 for
    * an int), or false and true, into x = b2f(cond), b2i(cond) or -b2i(cond) of cond or !cond: one set instruction
    * instead of a branch or two predicated moves. Conditional expressions (c ? 1.0 : 0.0) come here as such ifs.
    */
   if (try_bool_select(ir)) {
      this->made_progress = true;
      return visit_continue;
   }

   /* Turn:
    *
    *     if (cond) {
    *     } else {
    *         do_work();
    *     }
    *
    * into :
    *
    *     if (!cond)
    *         do_work();
    *
    * which avoids control flow for "else" (which is usually more
    * expensive than normal operations), and the "not" can usually be
    * folded into the generation of "cond" anyway.
    */
   if (ir->then_instructions.is_empty()) {
      ir->condition = new(ralloc_parent(ir->condition))
	 ir_expression(ir_unop_logic_not, ir->condition);
      ir->else_instructions.move_nodes_to(&ir->then_instructions);
      this->made_progress = true;
   }

   return visit_continue;
}
