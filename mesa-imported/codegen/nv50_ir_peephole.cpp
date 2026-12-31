/*
 * Copyright 2011 Christoph Bumiller
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include <ctime>
#include <unordered_map>
#include <algorithm>
#include "codegen/nv50_ir.h"
#include <map>
#include <vector>
#include <set>
#include "codegen/nv50_ir_target.h"
#include "codegen/nv50_ir_build_util.h"

extern "C" {
#include "util/u_math.h"
}

thread_local bool nv50_ir_prera_reduced;

namespace nv50_ir {

bool
Instruction::isNop() const
{
   if (op == OP_PHI || op == OP_SPLIT || op == OP_MERGE || op == OP_CONSTRAINT)
      return true;
   if (terminator || join) // XXX: should terminator imply flow ?
      return false;
   if (op == OP_ATOM)
      return false;
   if (!fixed && op == OP_NOP)
      return true;

   if (defExists(0) && def(0).rep()->reg.data.id < 0) {
      // uam: only a no-op when no result got a register (a used predicate output keeps the instruction)
      for (int d = 1; defExists(d); ++d)
         if (def(d).rep()->reg.data.id >= 0)
            return false;
      return true;
   }

   if (op == OP_MOV || op == OP_UNION) {
      if (!getDef(0)->equals(getSrc(0)))
         return false;
      if (op == OP_UNION)
         if (!def(0).rep()->equals(getSrc(1)))
            return false;
      return true;
   }

   return false;
}

bool Instruction::isDead() const
{
   if (op == OP_STORE ||
       op == OP_EXPORT ||
       op == OP_ATOM ||
       op == OP_SUSTB || op == OP_SUSTP || op == OP_SUREDP || op == OP_SUREDB ||
       op == OP_WRSV)
      return false;

   for (int d = 0; defExists(d); ++d)
      if (getDef(d)->refCount() || getDef(d)->reg.data.id >= 0)
         return false;

   if (terminator || asFlow())
      return false;
   if (fixed)
      return false;

   return true;
};

// =============================================================================

class CopyPropagation : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

// Propagate all MOVs forward to make subsequent optimization easier, except if
// the sources stem from a phi, in which case we don't want to mess up potential
// swaps $rX <-> $rY, i.e. do not create live range overlaps of phi src and def.
bool
CopyPropagation::visit(BasicBlock *bb)
{
   Instruction *mov, *si, *next;

   for (mov = bb->getEntry(); mov; mov = next) {
      next = mov->next;
      if (mov->op != OP_MOV || mov->fixed || !mov->getSrc(0)->asLValue())
         continue;
      if (mov->getPredicate())
         continue;
      if (mov->def(0).getFile() != mov->src(0).getFile())
         continue;
      si = mov->getSrc(0)->getInsn();
      if (mov->getDef(0)->reg.data.id < 0 && si && si->op != OP_PHI) {
         // propagate
         mov->def(0).replace(mov->getSrc(0), false);
         delete_Instruction(prog, mov);
      }
   }
   return true;
}

// =============================================================================

class MergeSplits : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

// For SPLIT / MERGE pairs that operate on the same registers, replace the
// post-merge def with the SPLIT's source.
bool
MergeSplits::visit(BasicBlock *bb)
{
   Instruction *i, *next, *si;

   for (i = bb->getEntry(); i; i = next) {
      next = i->next;
      if (i->op != OP_MERGE || typeSizeof(i->dType) != 8)
         continue;
      si = i->getSrc(0)->getInsn();
      if (si->op != OP_SPLIT || si != i->getSrc(1)->getInsn())
         continue;
      i->def(0).replace(si->getSrc(0), false);
      delete_Instruction(prog, i);
   }

   return true;
}

// =============================================================================

class LoadPropagation : public Pass
{
private:
   virtual bool visit(BasicBlock *);

   void checkSwapSrc01(Instruction *);

   bool isCSpaceLoad(Instruction *);
   bool isImmdLoad(Instruction *);
   bool isAttribOrSharedLoad(Instruction *);
};

bool
LoadPropagation::isCSpaceLoad(Instruction *ld)
{
   return ld && ld->op == OP_LOAD && ld->src(0).getFile() == FILE_MEMORY_CONST;
}

bool
LoadPropagation::isImmdLoad(Instruction *ld)
{
   if (!ld || (ld->op != OP_MOV) ||
       ((typeSizeof(ld->dType) != 4) && (typeSizeof(ld->dType) != 8)))
      return false;

   // A 0 can be replaced with a register, so it doesn't count as an immediate.
   ImmediateValue val;
   return ld->src(0).getImmediate(val) && !val.isInteger(0);
}

bool
LoadPropagation::isAttribOrSharedLoad(Instruction *ld)
{
   return ld &&
      (ld->op == OP_VFETCH ||
       (ld->op == OP_LOAD &&
        (ld->src(0).getFile() == FILE_SHADER_INPUT ||
         ld->src(0).getFile() == FILE_MEMORY_SHARED)));
}

void
LoadPropagation::checkSwapSrc01(Instruction *insn)
{
   const Target *targ = prog->getTarget();
   if (!targ->getOpInfo(insn).commutative) {
      if (insn->op != OP_SET && insn->op != OP_SLCT &&
          insn->op != OP_SUB && insn->op != OP_XMAD)
         return;
      // XMAD is only commutative if both the CBCC and MRG flags are not set.
      if (insn->op == OP_XMAD &&
          (insn->subOp & NV50_IR_SUBOP_XMAD_CMODE_MASK) == NV50_IR_SUBOP_XMAD_CBCC)
         return;
      if (insn->op == OP_XMAD && (insn->subOp & NV50_IR_SUBOP_XMAD_MRG))
         return;
   }
   if (insn->src(1).getFile() != FILE_GPR)
      return;
   // This is the special OP_SET used for alphatesting, we can't reverse its
   // arguments as that will confuse the fixup code.
   if (insn->op == OP_SET && insn->subOp)
      return;

   Instruction *i0 = insn->getSrc(0)->getInsn();
   Instruction *i1 = insn->getSrc(1)->getInsn();

   // Swap sources to inline the less frequently used source. That way,
   // optimistically, it will eventually be able to remove the instruction.
   int i0refs = insn->getSrc(0)->refCount();
   int i1refs = insn->getSrc(1)->refCount();

   if ((isCSpaceLoad(i0) || isImmdLoad(i0)) && targ->insnCanLoad(insn, 1, i0)) {
      if ((!isImmdLoad(i1) && !isCSpaceLoad(i1)) ||
          !targ->insnCanLoad(insn, 1, i1) ||
          i0refs < i1refs)
         insn->swapSources(0, 1);
      else
         return;
   } else
   if (isAttribOrSharedLoad(i1)) {
      if (!isAttribOrSharedLoad(i0))
         insn->swapSources(0, 1);
      else
         return;
   } else {
      return;
   }

   if (insn->op == OP_SET || insn->op == OP_SET_AND ||
       insn->op == OP_SET_OR || insn->op == OP_SET_XOR)
      insn->asCmp()->setCond = reverseCondCode(insn->asCmp()->setCond);
   else
   if (insn->op == OP_SLCT)
      insn->asCmp()->setCond = inverseCondCode(insn->asCmp()->setCond);
   else
   if (insn->op == OP_SUB) {
      insn->src(0).mod = insn->src(0).mod ^ Modifier(NV50_IR_MOD_NEG);
      insn->src(1).mod = insn->src(1).mod ^ Modifier(NV50_IR_MOD_NEG);
   } else
   if (insn->op == OP_XMAD) {
      // swap h1 flags
      uint16_t h1 = (insn->subOp >> 1 & NV50_IR_SUBOP_XMAD_H1(0)) |
                    (insn->subOp << 1 & NV50_IR_SUBOP_XMAD_H1(1));
      insn->subOp = (insn->subOp & ~NV50_IR_SUBOP_XMAD_H1_MASK) | h1;
   }
}

bool
LoadPropagation::visit(BasicBlock *bb)
{
   const Target *targ = prog->getTarget();
   Instruction *next;

   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;

      if (i->op == OP_CALL) // calls have args as sources, they must be in regs
         continue;

      if (i->op == OP_PFETCH) // pfetch expects arg1 to be a reg
         continue;

      if (i->srcExists(1))
         checkSwapSrc01(i);

      for (int s = 0; i->srcExists(s); ++s) {
         Instruction *ld = i->getSrc(s)->getInsn();

         if (!ld || ld->fixed || (ld->op != OP_LOAD && ld->op != OP_MOV))
            continue;
         if (!targ->insnCanLoad(i, s, ld))
            continue;

         // propagate !
         i->setSrc(s, ld->getSrc(0));
         if (ld->src(0).isIndirect(0))
            i->setIndirect(s, 0, ld->getIndirect(0, 0));

         if (ld->getDef(0)->refCount() == 0)
            delete_Instruction(prog, ld);
      }
   }
   return true;
}

// =============================================================================

class IndirectPropagation : public Pass
{
private:
   virtual bool visit(BasicBlock *);

   BuildUtil bld;
};

// uam: the value a chain of plain register copies starts from
static Value *
copyRoot(Value *v)
{
   for (int n = 0; n < 8; ++n) {
      Instruction *i = v->getUniqueInsn();
      if (!i || i->op != OP_MOV || i->src(0).mod || i->predSrc >= 0 || !i->getSrc(0)->asLValue() ||
          i->getSrc(0)->reg.file != v->reg.file || typeSizeof(i->dType) != 4)
         return v;
      v = i->getSrc(0);
   }
   return v;
}

bool
IndirectPropagation::visit(BasicBlock *bb)
{
   const Target *targ = prog->getTarget();
   Instruction *next;

   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;

      bld.setPosition(i, false);

      for (int s = 0; i->srcExists(s); ++s) {
         Instruction *insn;
         ImmediateValue imm;
         if (!i->src(s).isIndirect(0))
            continue;
         insn = i->getIndirect(s, 0)->getInsn();
         if (!insn)
            continue;
         // uam: copies of the address, and constant terms of a shifted sum ((a + c) << n = (a << n) + (c << n),
         // the byte offset of array element index + c), move into the instruction's offset
         for (int n = 0; n < 6 && insn; ++n) {
            ImmediateValue sh, c, m;
            Instruction *si;
            if (insn->op == OP_MOV && !insn->src(0).mod && insn->predSrc < 0 &&
                insn->src(0).getFile() == targ->nativeFile(FILE_ADDRESS) && insn->getSrc(0)->asLValue()) {
               i->setIndirect(s, 0, insn->getSrc(0));
            } else if (insn->op == OP_SHLADD && insn->predSrc < 0 && !insn->src(0).mod && !insn->src(2).mod &&
                       !isFloatType(insn->dType) && typeSizeof(insn->dType) == 4 && !insn->subOp &&
                       insn->src(1).getImmediate(m) && m.reg.data.u32 < 32 && insn->src(2).getImmediate(c) &&
                       insn->src(0).getFile() == targ->nativeFile(FILE_ADDRESS) &&
                       targ->insnCanLoadOffset(i, s, i->src(s).get()->reg.data.offset + c.reg.data.s32)) {
               i->setIndirect(s, 0, bld.mkOp2v(OP_SHL, TYPE_U32, bld.getSSA(), copyRoot(insn->getSrc(0)),
                                               bld.mkImm(m.reg.data.u32)));
               i->setSrc(s, cloneShallow(func, i->getSrc(s)));
               i->src(s).get()->reg.data.offset += c.reg.data.u32;
            } else if (insn->op == OP_SHL && insn->predSrc < 0 && !insn->src(0).mod && !isFloatType(insn->dType) &&
                       typeSizeof(insn->dType) == 4 && insn->src(1).getImmediate(sh) && sh.reg.data.u32 < 32 &&
                       (si = copyRoot(insn->getSrc(0))->getUniqueInsn()) && si->predSrc < 0 && !si->subOp &&
                       typeSizeof(si->dType) == 4 && !isFloatType(si->dType) && !si->src(0).mod &&
                       !si->src(1).mod && !si->saturate && si->flagsDef < 0 && si->flagsSrc < 0 &&
                       ((si->op == OP_SHL && si->src(1).getImmediate(m) && m.reg.data.u32 + sh.reg.data.u32 < 32 &&
                         (c.reg.data.u32 = 0, true) && si->src(0).getFile() == targ->nativeFile(FILE_ADDRESS)) ||
                        (si->op == OP_ADD && si->src(1).getImmediate(c) &&
                         si->src(0).getFile() == targ->nativeFile(FILE_ADDRESS)) ||
                        (si->op == OP_SHLADD && !si->src(2).mod && si->src(1).getImmediate(m) &&
                         si->src(2).getImmediate(c) && m.reg.data.u32 + sh.reg.data.u32 < 32)) &&
                       targ->insnCanLoadOffset(i, s, i->src(s).get()->reg.data.offset +
                                               (int32_t)(c.reg.data.u32 << sh.reg.data.u32))) {
               const uint32_t shift = sh.reg.data.u32 + (si->op != OP_ADD ? m.reg.data.u32 : 0);
               i->setIndirect(s, 0, bld.mkOp2v(OP_SHL, TYPE_U32, bld.getSSA(), copyRoot(si->getSrc(0)),
                                               bld.mkImm(shift)));
               i->setSrc(s, cloneShallow(func, i->getSrc(s)));
               i->src(s).get()->reg.data.offset += c.reg.data.u32 << sh.reg.data.u32;
            } else {
               break;
            }
            insn = i->getIndirect(s, 0)->getInsn();
         }
         if (!insn)
            continue;
         // uam: a global address base64 + offset32 whose offset has a constant term (index + c, index << n + c,
         // (index + c) << n): the constant goes into the access's offset, so neighbouring elements share one 64-bit
         // address (the 32-bit offset of an access inside its buffer does not wrap)
         if (insn->op == OP_ADD && typeSizeof(insn->dType) == 8 && !isFloatType(insn->dType) && insn->predSrc < 0 &&
             !insn->subOp && !insn->src(0).mod && !insn->src(1).mod && insn->flagsDef < 0 && insn->flagsSrc < 0 &&
             i->src(s).getFile() == FILE_MEMORY_GLOBAL && !getenv("UAM_NO_GLOBAL_OFFSET_FOLD")) {
            int o = insn->getSrc(0)->reg.size == 4 ? 0 : insn->getSrc(1)->reg.size == 4 ? 1 : -1;
            Instruction *oi = o >= 0 && insn->getSrc(o)->reg.file == FILE_GPR ? insn->getSrc(o)->getUniqueInsn() : NULL;
            auto plain = [](const Instruction *x) {
               return x && x->predSrc < 0 && !x->subOp && typeSizeof(x->dType) == 4 && !isFloatType(x->dType) &&
                      !x->saturate && x->flagsDef < 0 && x->flagsSrc < 0 && !x->src(0).mod &&
                      (!x->srcExists(1) || !x->src(1).mod) && (!x->srcExists(2) || !x->src(2).mod);
            };
            Value *root = NULL;
            uint32_t shift = 0, cst = 0;
            ImmediateValue m, c;
            if (plain(oi) && oi->op == OP_ADD && oi->src(1).getImmediate(c)) {
               root = oi->getSrc(0); cst = c.reg.data.u32;
            } else if (plain(oi) && oi->op == OP_SHLADD && oi->src(1).getImmediate(m) && m.reg.data.u32 < 32 &&
                       oi->src(2).getImmediate(c)) {
               root = oi->getSrc(0); shift = m.reg.data.u32; cst = c.reg.data.u32;
            } else if (plain(oi) && oi->op == OP_SHL && oi->src(1).getImmediate(m) && m.reg.data.u32 < 32) {
               Instruction *ai = oi->getSrc(0)->getUniqueInsn();
               ImmediateValue m2;
               if (plain(ai) && ai->op == OP_ADD && ai->src(1).getImmediate(c)) {
                  root = ai->getSrc(0); shift = m.reg.data.u32; cst = c.reg.data.u32 << shift;
               } else if (plain(ai) && ai->op == OP_SHLADD && ai->src(1).getImmediate(m2) &&
                          m2.reg.data.u32 + m.reg.data.u32 < 32 && ai->src(2).getImmediate(c)) {
                  root = ai->getSrc(0); shift = m.reg.data.u32 + m2.reg.data.u32; cst = c.reg.data.u32 << m.reg.data.u32;
               }
            }
            if (root && root->reg.file == FILE_GPR && cst &&
                targ->insnCanLoadOffset(i, s, i->src(s).get()->reg.data.offset + (int32_t)cst)) {
               Value *off = shift ? bld.mkOp2v(OP_SHL, TYPE_U32, bld.getSSA(), root, bld.mkImm(shift)) : root;
               Value *addr = bld.getSSA(8);
               bld.mkOp2(OP_ADD, insn->dType, addr, o == 0 ? off : insn->getSrc(0), o == 0 ? insn->getSrc(1) : off);
               i->setIndirect(s, 0, addr);
               i->setSrc(s, cloneShallow(func, i->getSrc(s)));
               i->src(s).get()->reg.data.offset += cst;
            }
            continue;
         }
         if (insn->op == OP_ADD && !isFloatType(insn->dType)) {
            if (insn->src(0).getFile() != targ->nativeFile(FILE_ADDRESS) ||
                !insn->src(1).getImmediate(imm) ||
                !targ->insnCanLoadOffset(i, s, imm.reg.data.s32))
               continue;
            i->setIndirect(s, 0, insn->getSrc(0));
            i->setSrc(s, cloneShallow(func, i->getSrc(s)));
            i->src(s).get()->reg.data.offset += imm.reg.data.u32;
         } else if (insn->op == OP_SUB && !isFloatType(insn->dType)) {
            if (insn->src(0).getFile() != targ->nativeFile(FILE_ADDRESS) ||
                !insn->src(1).getImmediate(imm) ||
                !targ->insnCanLoadOffset(i, s, -imm.reg.data.s32))
               continue;
            i->setIndirect(s, 0, insn->getSrc(0));
            i->setSrc(s, cloneShallow(func, i->getSrc(s)));
            i->src(s).get()->reg.data.offset -= imm.reg.data.u32;
         } else if (insn->op == OP_MOV) {
            if (!insn->src(0).getImmediate(imm) ||
                !targ->insnCanLoadOffset(i, s, imm.reg.data.s32))
               continue;
            i->setIndirect(s, 0, NULL);
            i->setSrc(s, cloneShallow(func, i->getSrc(s)));
            i->src(s).get()->reg.data.offset += imm.reg.data.u32;
         } else if (insn->op == OP_SHLADD) {
            if (!insn->src(2).getImmediate(imm) ||
                !targ->insnCanLoadOffset(i, s, imm.reg.data.s32))
               continue;
            i->setIndirect(s, 0, bld.mkOp2v(
               OP_SHL, TYPE_U32, bld.getSSA(), insn->getSrc(0), insn->getSrc(1)));
            i->setSrc(s, cloneShallow(func, i->getSrc(s)));
            i->src(s).get()->reg.data.offset += imm.reg.data.u32;
         }
      }
   }
   return true;
}

// =============================================================================

// Evaluate constant expressions.
class ConstantFolding : public Pass
{
public:
   bool foldAll(Program *);

private:
   virtual bool visit(BasicBlock *);

   void expr(Instruction *, ImmediateValue&, ImmediateValue&);
   void expr(Instruction *, ImmediateValue&, ImmediateValue&, ImmediateValue&);
   /* true if i was deleted */
   bool opnd(Instruction *i, ImmediateValue&, int s);
   void opnd3(Instruction *, ImmediateValue&);

   void unary(Instruction *, const ImmediateValue&);

   void tryCollapseChainedMULs(Instruction *, const int s, ImmediateValue&);

   CmpInstruction *findOriginForTestWithZero(Value *);

   bool createMul(DataType ty, Value *def, Value *a, int64_t b, Value *c);

   unsigned int foldCount;

   BuildUtil bld;
};

// TODO: remember generated immediates and only revisit these
bool
ConstantFolding::foldAll(Program *prog)
{
   unsigned int iterCount = 0;
   do {
      foldCount = 0;
      if (!run(prog))
         return false;
   } while (foldCount && ++iterCount < 2);
   return true;
}

bool
ConstantFolding::visit(BasicBlock *bb)
{
   Instruction *i, *next;

   for (i = bb->getEntry(); i; i = next) {
      next = i->next;
      if (i->op == OP_MOV || i->op == OP_CALL)
         continue;

      ImmediateValue src0, src1, src2;

      if (i->srcExists(2) &&
          i->src(0).getImmediate(src0) &&
          i->src(1).getImmediate(src1) &&
          i->src(2).getImmediate(src2)) {
         expr(i, src0, src1, src2);
      } else
      if (i->srcExists(1) &&
          i->src(0).getImmediate(src0) && i->src(1).getImmediate(src1)) {
         expr(i, src0, src1);
      } else
      if (i->srcExists(0) && i->src(0).getImmediate(src0)) {
         if (opnd(i, src0, 0))
            continue;
      } else
      if (i->srcExists(1) && i->src(1).getImmediate(src1)) {
         if (opnd(i, src1, 1))
            continue;
      }
      if (i->srcExists(2) && i->src(2).getImmediate(src2))
         opnd3(i, src2);
   }
   return true;
}

CmpInstruction *
ConstantFolding::findOriginForTestWithZero(Value *value)
{
   if (!value)
      return NULL;
   Instruction *insn = value->getInsn();
   if (!insn)
      return NULL;

   if (insn->asCmp() && insn->op != OP_SLCT)
      return insn->asCmp();

   /* Sometimes mov's will sneak in as a result of other folding. This gets
    * cleaned up later.
    */
   if (insn->op == OP_MOV)
      return findOriginForTestWithZero(insn->getSrc(0));

   /* Deal with AND 1.0 here since nv50 can't fold into boolean float */
   if (insn->op == OP_AND) {
      int s = 0;
      ImmediateValue imm;
      if (!insn->src(s).getImmediate(imm)) {
         s = 1;
         if (!insn->src(s).getImmediate(imm))
            return NULL;
      }
      if (imm.reg.data.f32 != 1.0f)
         return NULL;
      /* TODO: Come up with a way to handle the condition being inverted */
      if (insn->src(!s).mod != Modifier(0))
         return NULL;
      return findOriginForTestWithZero(insn->getSrc(!s));
   }

   return NULL;
}

void
Modifier::applyTo(ImmediateValue& imm) const
{
   if (!bits) // avoid failure if imm.reg.type is unhandled (e.g. b128)
      return;
   switch (imm.reg.type) {
   case TYPE_F32:
      if (bits & NV50_IR_MOD_ABS)
         imm.reg.data.f32 = fabsf(imm.reg.data.f32);
      if (bits & NV50_IR_MOD_NEG)
         imm.reg.data.f32 = -imm.reg.data.f32;
      if (bits & NV50_IR_MOD_SAT) {
         if (imm.reg.data.f32 < 0.0f)
            imm.reg.data.f32 = 0.0f;
         else
         if (imm.reg.data.f32 > 1.0f)
            imm.reg.data.f32 = 1.0f;
      }
      assert(!(bits & NV50_IR_MOD_NOT));
      break;

   case TYPE_S8: // NOTE: will be extended
   case TYPE_S16:
   case TYPE_S32:
   case TYPE_U8: // NOTE: treated as signed
   case TYPE_U16:
   case TYPE_U32:
      if (bits & NV50_IR_MOD_ABS)
         imm.reg.data.s32 = (imm.reg.data.s32 >= 0) ?
            imm.reg.data.s32 : -imm.reg.data.s32;
      if (bits & NV50_IR_MOD_NEG)
         imm.reg.data.s32 = -imm.reg.data.s32;
      if (bits & NV50_IR_MOD_NOT)
         imm.reg.data.s32 = ~imm.reg.data.s32;
      break;

   case TYPE_F64:
      if (bits & NV50_IR_MOD_ABS)
         imm.reg.data.f64 = fabs(imm.reg.data.f64);
      if (bits & NV50_IR_MOD_NEG)
         imm.reg.data.f64 = -imm.reg.data.f64;
      if (bits & NV50_IR_MOD_SAT) {
         if (imm.reg.data.f64 < 0.0)
            imm.reg.data.f64 = 0.0;
         else
         if (imm.reg.data.f64 > 1.0)
            imm.reg.data.f64 = 1.0;
      }
      assert(!(bits & NV50_IR_MOD_NOT));
      break;

   default:
      assert(!"invalid/unhandled type");
      imm.reg.data.u64 = 0;
      break;
   }
}

operation
Modifier::getOp() const
{
   switch (bits) {
   case NV50_IR_MOD_ABS: return OP_ABS;
   case NV50_IR_MOD_NEG: return OP_NEG;
   case NV50_IR_MOD_SAT: return OP_SAT;
   case NV50_IR_MOD_NOT: return OP_NOT;
   case 0:
      return OP_MOV;
   default:
      return OP_CVT;
   }
}

void
ConstantFolding::expr(Instruction *i,
                      ImmediateValue &imm0, ImmediateValue &imm1)
{
   struct Storage *const a = &imm0.reg, *const b = &imm1.reg;
   struct Storage res;
   DataType type = i->dType;

   memset(&res.data, 0, sizeof(res.data));

   switch (i->op) {
   case OP_MAD:
   case OP_FMA:
   case OP_MUL:
      if (i->dnz && i->dType == TYPE_F32) {
         if (!isfinite(a->data.f32))
            a->data.f32 = 0.0f;
         if (!isfinite(b->data.f32))
            b->data.f32 = 0.0f;
      }
      switch (i->dType) {
      case TYPE_F32:
         res.data.f32 = a->data.f32 * b->data.f32 * exp2f(i->postFactor);
         break;
      case TYPE_F64: res.data.f64 = a->data.f64 * b->data.f64; break;
      case TYPE_S32:
         if (i->subOp == NV50_IR_SUBOP_MUL_HIGH) {
            res.data.s32 = ((int64_t)a->data.s32 * b->data.s32) >> 32;
            break;
         }
         /* fallthrough */
      case TYPE_U32:
         if (i->subOp == NV50_IR_SUBOP_MUL_HIGH) {
            res.data.u32 = ((uint64_t)a->data.u32 * b->data.u32) >> 32;
            break;
         }
         res.data.u32 = a->data.u32 * b->data.u32; break;
      default:
         return;
      }
      break;
   case OP_DIV:
      if (b->data.u32 == 0)
         break;
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = a->data.f32 / b->data.f32; break;
      case TYPE_F64: res.data.f64 = a->data.f64 / b->data.f64; break;
      case TYPE_S32: res.data.s32 = a->data.s32 / b->data.s32; break;
      case TYPE_U32: res.data.u32 = a->data.u32 / b->data.u32; break;
      default:
         return;
      }
      break;
   case OP_ADD:
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = a->data.f32 + b->data.f32; break;
      case TYPE_F64: res.data.f64 = a->data.f64 + b->data.f64; break;
      case TYPE_S32:
      case TYPE_U32: res.data.u32 = a->data.u32 + b->data.u32; break;
      default:
         return;
      }
      break;
   case OP_SUB:
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = a->data.f32 - b->data.f32; break;
      case TYPE_F64: res.data.f64 = a->data.f64 - b->data.f64; break;
      case TYPE_S32:
      case TYPE_U32: res.data.u32 = a->data.u32 - b->data.u32; break;
      default:
         return;
      }
      break;
   case OP_POW:
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = pow(a->data.f32, b->data.f32); break;
      case TYPE_F64: res.data.f64 = pow(a->data.f64, b->data.f64); break;
      default:
         return;
      }
      break;
   case OP_MAX:
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = MAX2(a->data.f32, b->data.f32); break;
      case TYPE_F64: res.data.f64 = MAX2(a->data.f64, b->data.f64); break;
      case TYPE_S32: res.data.s32 = MAX2(a->data.s32, b->data.s32); break;
      case TYPE_U32: res.data.u32 = MAX2(a->data.u32, b->data.u32); break;
      default:
         return;
      }
      break;
   case OP_MIN:
      switch (i->dType) {
      case TYPE_F32: res.data.f32 = MIN2(a->data.f32, b->data.f32); break;
      case TYPE_F64: res.data.f64 = MIN2(a->data.f64, b->data.f64); break;
      case TYPE_S32: res.data.s32 = MIN2(a->data.s32, b->data.s32); break;
      case TYPE_U32: res.data.u32 = MIN2(a->data.u32, b->data.u32); break;
      default:
         return;
      }
      break;
   case OP_AND:
      res.data.u64 = a->data.u64 & b->data.u64;
      break;
   case OP_OR:
      res.data.u64 = a->data.u64 | b->data.u64;
      break;
   case OP_XOR:
      res.data.u64 = a->data.u64 ^ b->data.u64;
      break;
   case OP_SHL:
      res.data.u32 = a->data.u32 << b->data.u32;
      break;
   case OP_SHR:
      switch (i->dType) {
      case TYPE_S32: res.data.s32 = a->data.s32 >> b->data.u32; break;
      case TYPE_U32: res.data.u32 = a->data.u32 >> b->data.u32; break;
      default:
         return;
      }
      break;
   case OP_SLCT:
      if (a->data.u32 != b->data.u32)
         return;
      res.data.u32 = a->data.u32;
      break;
   case OP_EXTBF: {
      int offset = b->data.u32 & 0xff;
      int width = (b->data.u32 >> 8) & 0xff;
      int rshift = offset;
      int lshift = 0;
      if (width == 0) {
         res.data.u32 = 0;
         break;
      }
      if (width + offset < 32) {
         rshift = 32 - width;
         lshift = 32 - width - offset;
      }
      if (i->subOp == NV50_IR_SUBOP_EXTBF_REV)
         res.data.u32 = util_bitreverse(a->data.u32);
      else
         res.data.u32 = a->data.u32;
      switch (i->dType) {
      case TYPE_S32: res.data.s32 = (res.data.s32 << lshift) >> rshift; break;
      case TYPE_U32: res.data.u32 = (res.data.u32 << lshift) >> rshift; break;
      default:
         return;
      }
      break;
   }
   case OP_POPCNT:
      res.data.u32 = util_bitcount(a->data.u32 & b->data.u32);
      break;
   case OP_PFETCH:
      // The two arguments to pfetch are logically added together. Normally
      // the second argument will not be constant, but that can happen.
      res.data.u32 = a->data.u32 + b->data.u32;
      type = TYPE_U32;
      break;
   case OP_MERGE:
      switch (i->dType) {
      case TYPE_U64:
      case TYPE_S64:
      case TYPE_F64:
         res.data.u64 = (((uint64_t)b->data.u32) << 32) | a->data.u32;
         break;
      default:
         return;
      }
      break;
   default:
      return;
   }
   ++foldCount;

   i->src(0).mod = Modifier(0);
   i->src(1).mod = Modifier(0);
   i->postFactor = 0;

   i->setSrc(0, new_ImmediateValue(i->bb->getProgram(), res.data.u32));
   i->setSrc(1, NULL);

   i->getSrc(0)->reg.data = res.data;
   i->getSrc(0)->reg.type = type;
   i->getSrc(0)->reg.size = typeSizeof(type);

   switch (i->op) {
   case OP_MAD:
   case OP_FMA: {
      ImmediateValue src0, src1 = *i->getSrc(0)->asImm();

      // Move the immediate into position 1, where we know it might be
      // emittable. However it might not be anyways, as there may be other
      // restrictions, so move it into a separate LValue.
      bld.setPosition(i, false);
      i->op = OP_ADD;
      i->dnz = 0;
      i->setSrc(1, bld.mkMov(bld.getSSA(type), i->getSrc(0), type)->getDef(0));
      i->setSrc(0, i->getSrc(2));
      i->src(0).mod = i->src(2).mod;
      i->setSrc(2, NULL);

      if (i->src(0).getImmediate(src0))
         expr(i, src0, src1);
      else
         opnd(i, src1, 1);
      break;
   }
   case OP_PFETCH:
      // Leave PFETCH alone... we just folded its 2 args into 1.
      break;
   default:
      i->op = i->saturate ? OP_SAT : OP_MOV;
      if (i->saturate)
         unary(i, *i->getSrc(0)->asImm());
      break;
   }
   i->subOp = 0;
}

void
ConstantFolding::expr(Instruction *i,
                      ImmediateValue &imm0,
                      ImmediateValue &imm1,
                      ImmediateValue &imm2)
{
   struct Storage *const a = &imm0.reg, *const b = &imm1.reg, *const c = &imm2.reg;
   struct Storage res;

   memset(&res.data, 0, sizeof(res.data));

   switch (i->op) {
   case OP_INSBF: {
      int offset = b->data.u32 & 0xff;
      int width = (b->data.u32 >> 8) & 0xff;
      unsigned bitmask = ((1 << width) - 1) << offset;
      res.data.u32 = ((a->data.u32 << offset) & bitmask) | (c->data.u32 & ~bitmask);
      break;
   }
   case OP_MAD:
   case OP_FMA: {
      switch (i->dType) {
      case TYPE_F32:
         res.data.f32 = a->data.f32 * b->data.f32 * exp2f(i->postFactor) +
            c->data.f32;
         break;
      case TYPE_F64:
         res.data.f64 = a->data.f64 * b->data.f64 + c->data.f64;
         break;
      case TYPE_S32:
         if (i->subOp == NV50_IR_SUBOP_MUL_HIGH) {
            res.data.s32 = ((int64_t)a->data.s32 * b->data.s32 >> 32) + c->data.s32;
            break;
         }
         /* fallthrough */
      case TYPE_U32:
         if (i->subOp == NV50_IR_SUBOP_MUL_HIGH) {
            res.data.u32 = ((uint64_t)a->data.u32 * b->data.u32 >> 32) + c->data.u32;
            break;
         }
         res.data.u32 = a->data.u32 * b->data.u32 + c->data.u32;
         break;
      default:
         return;
      }
      break;
   }
   case OP_SHLADD:
      res.data.u32 = (a->data.u32 << b->data.u32) + c->data.u32;
      break;
   default:
      return;
   }

   ++foldCount;
   i->src(0).mod = Modifier(0);
   i->src(1).mod = Modifier(0);
   i->src(2).mod = Modifier(0);

   i->setSrc(0, new_ImmediateValue(i->bb->getProgram(), res.data.u32));
   i->setSrc(1, NULL);
   i->setSrc(2, NULL);

   i->getSrc(0)->reg.data = res.data;
   i->getSrc(0)->reg.type = i->dType;
   i->getSrc(0)->reg.size = typeSizeof(i->dType);

   i->op = OP_MOV;
}

void
ConstantFolding::unary(Instruction *i, const ImmediateValue &imm)
{
   Storage res;

   if (i->dType != TYPE_F32)
      return;
   switch (i->op) {
   case OP_NEG: res.data.f32 = -imm.reg.data.f32; break;
   case OP_ABS: res.data.f32 = fabsf(imm.reg.data.f32); break;
   case OP_SAT: res.data.f32 = CLAMP(imm.reg.data.f32, 0.0f, 1.0f); break;
   case OP_RCP: res.data.f32 = 1.0f / imm.reg.data.f32; break;
   case OP_RSQ: res.data.f32 = 1.0f / sqrtf(imm.reg.data.f32); break;
   case OP_LG2: res.data.f32 = log2f(imm.reg.data.f32); break;
   case OP_EX2: res.data.f32 = exp2f(imm.reg.data.f32); break;
   case OP_SIN: res.data.f32 = sinf(imm.reg.data.f32); break;
   case OP_COS: res.data.f32 = cosf(imm.reg.data.f32); break;
   case OP_SQRT: res.data.f32 = sqrtf(imm.reg.data.f32); break;
   case OP_PRESIN:
   case OP_PREEX2:
      // these should be handled in subsequent OP_SIN/COS/EX2
      res.data.f32 = imm.reg.data.f32;
      break;
   default:
      return;
   }
   i->op = OP_MOV;
   i->setSrc(0, new_ImmediateValue(i->bb->getProgram(), res.data.f32));
   i->src(0).mod = Modifier(0);
}

void
ConstantFolding::tryCollapseChainedMULs(Instruction *mul2,
                                        const int s, ImmediateValue& imm2)
{
   const int t = s ? 0 : 1;
   Instruction *insn;
   Instruction *mul1 = NULL; // mul1 before mul2
   int e = 0;
   float f = imm2.reg.data.f32 * exp2f(mul2->postFactor);
   ImmediateValue imm1;

   assert(mul2->op == OP_MUL && mul2->dType == TYPE_F32);

   if (mul2->getSrc(t)->refCount() == 1) {
      insn = mul2->getSrc(t)->getInsn();
      if (!mul2->src(t).mod && insn->op == OP_MUL && insn->dType == TYPE_F32)
         mul1 = insn;
      if (mul1 && !mul1->saturate) {
         int s1;

         if (mul1->src(s1 = 0).getImmediate(imm1) ||
             mul1->src(s1 = 1).getImmediate(imm1)) {
            bld.setPosition(mul1, false);
            // a = mul r, imm1
            // d = mul a, imm2 -> d = mul r, (imm1 * imm2)
            mul1->setSrc(s1, bld.loadImm(NULL, f * imm1.reg.data.f32));
            mul1->src(s1).mod = Modifier(0);
            mul2->def(0).replace(mul1->getDef(0), false);
            mul1->saturate = mul2->saturate;
         } else
         if (prog->getTarget()->isPostMultiplySupported(OP_MUL, f * exp2f(mul1->postFactor), e)) {
            // c = mul a, b
            // d = mul c, imm   -> d = mul_x_imm a, b
            // (the post factor mul1 already has is part of the new one)
            mul1->postFactor = e;
            mul2->def(0).replace(mul1->getDef(0), false);
            if (f < 0)
               mul1->src(0).mod *= Modifier(NV50_IR_MOD_NEG);
            mul1->saturate = mul2->saturate;
         }
         return;
      }
   }
   if (mul2->getDef(0)->refCount() == 1 && !mul2->saturate) {
      // b = mul a, imm
      // d = mul b, c   -> d = mul_x_imm a, c
      int s2, t2;
      insn = (*mul2->getDef(0)->uses.begin())->getInsn();
      if (!insn)
         return;
      mul1 = mul2;
      mul2 = NULL;
      s2 = insn->getSrc(0) == mul1->getDef(0) ? 0 : 1;
      t2 = s2 ? 0 : 1;
      if (insn->op == OP_MUL && insn->dType == TYPE_F32)
         if (!insn->src(s2).mod && !insn->src(t2).getImmediate(imm1))
            mul2 = insn;
      if (mul2 && prog->getTarget()->isPostMultiplySupported(OP_MUL, f * exp2f(mul2->postFactor), e)) {
         // (the post factor mul2 already has is part of the new one)
         mul2->postFactor = e;
         mul2->setSrc(s2, mul1->src(t));
         if (f < 0)
            mul2->src(s2).mod *= Modifier(NV50_IR_MOD_NEG);
      }
   }
}

void
ConstantFolding::opnd3(Instruction *i, ImmediateValue &imm2)
{
   switch (i->op) {
   case OP_MAD:
   case OP_FMA:
      if (imm2.isInteger(0)) {
         i->op = OP_MUL;
         i->setSrc(2, NULL);
         foldCount++;
         return;
      }
      break;
   case OP_SHLADD:
      if (imm2.isInteger(0)) {
         i->op = OP_SHL;
         i->setSrc(2, NULL);
         foldCount++;
         return;
      }
      break;
   default:
      return;
   }
}

// uam: constant conversions follow the instruction's rounding mode (uint(0.8) is 0, not 1), and float to integer
// conversion saturates to the destination range with NaN giving 0, as F2I does
static double
cvtRoundToInt(double v, RoundMode rnd, bool onlyToInt)
{
   switch (rnd) {
   case ROUND_M: if (onlyToInt) return v; /* fallthrough */
   case ROUND_MI: return floor(v);
   case ROUND_Z: if (onlyToInt) return v; /* fallthrough */
   case ROUND_ZI: return trunc(v);
   case ROUND_P: if (onlyToInt) return v; /* fallthrough */
   case ROUND_PI: return ceil(v);
   case ROUND_N: if (onlyToInt) return v; /* fallthrough */
   default: return nearbyint(v);
   }
}

static int64_t
cvtFloatToInt(double v, RoundMode rnd, double lo, double hi)
{
   if (v != v)
      return 0;
   v = cvtRoundToInt(v, rnd, false);
   return (int64_t)CLAMP(v, lo, hi);
}

bool
ConstantFolding::createMul(DataType ty, Value *def, Value *a, int64_t b, Value *c)
{
   const Target *target = prog->getTarget();
   int64_t absB = llabs(b);

   //a * (2^shl) -> a << shl
   if (b >= 0 && util_is_power_of_two_or_zero64(b)) {
      int shl = util_logbase2_64(b);

      Value *res = c ? bld.getSSA(typeSizeof(ty)) : def;
      bld.mkOp2(OP_SHL, ty, res, a, bld.mkImm(shl));
      if (c)
         bld.mkOp2(OP_ADD, ty, def, res, c);

      return true;
   }

   //a * (2^shl + 1) -> a << shl + a
   //a * -(2^shl + 1) -> -a << shl - a
   //a * (2^shl - 1) -> a << shl - a
   //a * -(2^shl - 1) -> -a << shl + a
   // uam: the table had the sign of the added term wrong for negative factors (x * -17 gave -15x)
   if (typeSizeof(ty) == 4 &&
       (util_is_power_of_two_or_zero64(absB - 1) ||
        util_is_power_of_two_or_zero64(absB + 1)) &&
       target->isOpSupported(OP_SHLADD, TYPE_U32)) {
      bool subA = util_is_power_of_two_or_zero64(absB + 1);
      int shl = subA ? util_logbase2_64(absB + 1) : util_logbase2_64(absB - 1);

      Value *res = c ? bld.getSSA() : def;
      Instruction *insn = bld.mkOp3(OP_SHLADD, TYPE_U32, res, a, bld.mkImm(shl), a);
      if (b < 0)
         insn->src(0).mod = Modifier(NV50_IR_MOD_NEG);
      if (subA != (b < 0))
         insn->src(2).mod = Modifier(NV50_IR_MOD_NEG);

      if (c)
         bld.mkOp2(OP_ADD, TYPE_U32, def, res, c);

      return true;
   }

   if (typeSizeof(ty) == 4 && b >= 0 && b <= 0xffff &&
       target->isOpSupported(OP_XMAD, TYPE_U32)) {
      Value *tmp = bld.mkOp3v(OP_XMAD, TYPE_U32, bld.getSSA(),
                              a, bld.mkImm((uint32_t)b), c ? c : bld.mkImm(0));
      bld.mkOp3(OP_XMAD, TYPE_U32, def, a, bld.mkImm((uint32_t)b), tmp)->subOp =
         NV50_IR_SUBOP_XMAD_PSL | NV50_IR_SUBOP_XMAD_H1(0);

      return true;
   }

   return false;
}

// uam: number of low bits known to be zero in a 32-bit integer value (byte offsets built as index << 4 + 16 * k)
static int
knownLowZeroBits(Value *v, int depth)
{
   ImmediateValue imm;
   if (v->reg.file == FILE_IMMEDIATE) {
      const uint32_t u = v->asImm()->reg.data.u32;
      return u ? ffs(u) - 1 : 32;
   }
   Instruction *i = v->getUniqueInsn();
   // XMAD (how GM107 multiplies): (a.half * b.half) [<< 16 with PSL] + c; a high half keeps the bits above 16
   if (i && depth <= 6 && i->op == OP_XMAD && i->predSrc < 0 && !i->defExists(1) && typeSizeof(i->dType) == 4 &&
       i->flagsDef < 0 && i->flagsSrc < 0 && !i->saturate && !i->src(0).mod && !i->src(1).mod && !i->src(2).mod &&
       !(i->subOp & (NV50_IR_SUBOP_XMAD_MRG | NV50_IR_SUBOP_XMAD_CMODE_MASK)) &&
       !(i->subOp & ~(NV50_IR_SUBOP_XMAD_PSL | NV50_IR_SUBOP_XMAD_H1_MASK))) {
      int half[2];
      for (int k = 0; k < 2; ++k) {
         const int z = knownLowZeroBits(i->getSrc(k), depth + 1);
         half[k] = (i->subOp & NV50_IR_SUBOP_XMAD_H1(k)) ? MAX2(z - 16, 0) : z;
         if (half[k] >= 16)
            return knownLowZeroBits(i->getSrc(2), depth + 1); // a zero half: the product is 0
      }
      int prod = half[0] + half[1] + ((i->subOp & NV50_IR_SUBOP_XMAD_PSL) ? 16 : 0);
      return MIN2(MIN2(32, prod), knownLowZeroBits(i->getSrc(2), depth + 1));
   }
   if (!i || depth > 6 || i->predSrc >= 0 || i->defExists(1) || typeSizeof(i->dType) != 4 ||
       isFloatType(i->dType) || i->subOp || i->src(0).mod || (i->srcExists(1) && i->src(1).mod) ||
       (i->srcExists(2) && i->src(2).mod) || i->saturate || i->flagsDef >= 0 || i->flagsSrc >= 0)
      return 0;
   switch (i->op) {
   case OP_MOV:
      if (i->src(0).getImmediate(imm))
         return knownLowZeroBits(&imm, 0);
      return i->src(0).getFile() == FILE_GPR ? knownLowZeroBits(i->getSrc(0), depth + 1) : 0;
   case OP_SHL:
      if (!i->src(1).getImmediate(imm) || imm.reg.data.u32 >= 32)
         return 0;
      return MIN2(32, (int)imm.reg.data.u32 + knownLowZeroBits(i->getSrc(0), depth + 1));
   case OP_SHLADD:
      if (!i->src(1).getImmediate(imm) || imm.reg.data.u32 >= 32)
         return 0;
      return MIN2(MIN2(32, (int)imm.reg.data.u32 + knownLowZeroBits(i->getSrc(0), depth + 1)),
                  knownLowZeroBits(i->getSrc(2), depth + 1));
   case OP_ADD:
   case OP_SUB:
   case OP_OR:
   case OP_XOR:
      return MIN2(knownLowZeroBits(i->getSrc(0), depth + 1), knownLowZeroBits(i->getSrc(1), depth + 1));
   case OP_AND:
      return MAX2(knownLowZeroBits(i->getSrc(0), depth + 1), knownLowZeroBits(i->getSrc(1), depth + 1));
   case OP_MUL:
      if (i->subOp)
         return 0;
      return MIN2(32, knownLowZeroBits(i->getSrc(0), depth + 1) + knownLowZeroBits(i->getSrc(1), depth + 1));
   default:
      return 0;
   }
}

bool
ConstantFolding::opnd(Instruction *i, ImmediateValue &imm0, int s)
{
   const int t = !s;
   const operation op = i->op;
   Instruction *newi = i;
   bool deleted = false;

   switch (i->op) {
   case OP_SPLIT: {
      bld.setPosition(i, false);

      uint8_t size = i->getDef(0)->reg.size;
      uint8_t bitsize = size * 8;
      uint32_t mask = (1ULL << bitsize) - 1;
      assert(bitsize <= 32);

      uint64_t val = imm0.reg.data.u64;
      for (int8_t d = 0; i->defExists(d); ++d) {
         Value *def = i->getDef(d);
         assert(def->reg.size == size);

         newi = bld.mkMov(def, bld.mkImm((uint32_t)(val & mask)), TYPE_U32);
         val >>= bitsize;
      }
      delete_Instruction(prog, i);
      deleted = true;
      break;
   }
   case OP_MUL:
      if (i->dType == TYPE_F32 && !i->precise)
         tryCollapseChainedMULs(i, s, imm0);

      if (i->subOp == NV50_IR_SUBOP_MUL_HIGH) {
         assert(!isFloatType(i->sType));
         if (imm0.isInteger(1) && i->dType == TYPE_S32) {
            bld.setPosition(i, false);
            // Need to set to the sign value, which is a compare.
            newi = bld.mkCmp(OP_SET, CC_LT, TYPE_S32, i->getDef(0),
                             TYPE_S32, i->getSrc(t), bld.mkImm(0));
            delete_Instruction(prog, i);
            deleted = true;
         } else if (imm0.isInteger(0) || imm0.isInteger(1)) {
            // The high bits can't be set in this case (either mul by 0 or
            // unsigned by 1)
            i->op = OP_MOV;
            i->subOp = 0;
            i->setSrc(0, new_ImmediateValue(prog, 0u));
            i->src(0).mod = Modifier(0);
            i->setSrc(1, NULL);
         } else if (!imm0.isNegative() && imm0.isPow2()) {
            // Translate into a shift
            imm0.applyLog2();
            i->op = OP_SHR;
            i->subOp = 0;
            imm0.reg.data.u32 = 32 - imm0.reg.data.u32;
            i->setSrc(0, i->getSrc(t));
            i->src(0).mod = i->src(t).mod;
            i->setSrc(1, new_ImmediateValue(prog, imm0.reg.data.u32));
            i->src(1).mod = 0;
         }
      } else
      if (imm0.isInteger(0)) {
         i->op = OP_MOV;
         i->setSrc(0, new_ImmediateValue(prog, 0u));
         i->src(0).mod = Modifier(0);
         i->postFactor = 0;
         i->setSrc(1, NULL);
      } else
      if (!i->postFactor && (imm0.isInteger(1) || imm0.isInteger(-1))) {
         if (imm0.isNegative())
            i->src(t).mod = i->src(t).mod ^ Modifier(NV50_IR_MOD_NEG);
         i->op = i->src(t).mod.getOp();
         if (s == 0) {
            i->setSrc(0, i->getSrc(1));
            i->src(0).mod = i->src(1).mod;
            i->src(1).mod = 0;
         }
         if (i->op != OP_CVT)
            i->src(0).mod = 0;
         i->setSrc(1, NULL);
      } else
      if (!i->postFactor && (imm0.isInteger(2) || imm0.isInteger(-2))) {
         if (imm0.isNegative())
            i->src(t).mod = i->src(t).mod ^ Modifier(NV50_IR_MOD_NEG);
         i->op = OP_ADD;
         i->dnz = 0;
         i->setSrc(s, i->getSrc(t));
         i->src(s).mod = i->src(t).mod;
      } else
      if (!isFloatType(i->dType) && !i->src(t).mod) {
         bld.setPosition(i, false);
         int64_t b = typeSizeof(i->dType) == 8 ? imm0.reg.data.s64 : imm0.reg.data.s32;
         if (createMul(i->dType, i->getDef(0), i->getSrc(t), b, NULL)) {
            delete_Instruction(prog, i);
            deleted = true;
         }
      } else
      if (i->postFactor && i->sType == TYPE_F32) {
         /* Can't emit a postfactor with an immediate, have to fold it in */
         i->setSrc(s, new_ImmediateValue(
                      prog, imm0.reg.data.f32 * exp2f(i->postFactor)));
         i->postFactor = 0;
      }
      break;
   case OP_FMA:
   case OP_MAD:
      if (imm0.isInteger(0)) {
         i->setSrc(0, i->getSrc(2));
         i->src(0).mod = i->src(2).mod;
         i->setSrc(1, NULL);
         i->setSrc(2, NULL);
         i->op = i->src(0).mod.getOp();
         if (i->op != OP_CVT)
            i->src(0).mod = 0;
      } else
      if (i->subOp != NV50_IR_SUBOP_MUL_HIGH &&
          (imm0.isInteger(1) || imm0.isInteger(-1))) {
         if (imm0.isNegative())
            i->src(t).mod = i->src(t).mod ^ Modifier(NV50_IR_MOD_NEG);
         if (s == 0) {
            i->setSrc(0, i->getSrc(1));
            i->src(0).mod = i->src(1).mod;
         }
         i->setSrc(1, i->getSrc(2));
         i->src(1).mod = i->src(2).mod;
         i->setSrc(2, NULL);
         i->dnz = 0;
         i->op = OP_ADD;
      } else
      if (!isFloatType(i->dType) && !i->subOp && !i->src(t).mod && !i->src(2).mod) {
         bld.setPosition(i, false);
         int64_t b = typeSizeof(i->dType) == 8 ? imm0.reg.data.s64 : imm0.reg.data.s32;
         if (createMul(i->dType, i->getDef(0), i->getSrc(t), b, i->getSrc(2))) {
            delete_Instruction(prog, i);
            deleted = true;
         }
      }
      break;
   case OP_SUB:
      if (imm0.isInteger(0) && s == 0 && typeSizeof(i->dType) == 8 &&
          !isFloatType(i->dType))
         break;
      /* fallthrough */
   case OP_ADD:
      if (i->usesFlags())
         break;
      if (imm0.isInteger(0)) {
         if (s == 0) {
            i->setSrc(0, i->getSrc(1));
            i->src(0).mod = i->src(1).mod;
            if (i->op == OP_SUB)
               i->src(0).mod = i->src(0).mod ^ Modifier(NV50_IR_MOD_NEG);
         }
         i->setSrc(1, NULL);
         i->op = i->src(0).mod.getOp();
         if (i->op != OP_CVT)
            i->src(0).mod = Modifier(0);
      }
      break;

   case OP_DIV:
      if (s != 1 || (i->dType != TYPE_S32 && i->dType != TYPE_U32))
         break;
      bld.setPosition(i, false);
      if (imm0.reg.data.u32 == 0) {
         break;
      } else
      if (imm0.reg.data.u32 == 1) {
         i->op = OP_MOV;
         i->setSrc(1, NULL);
      } else
      if (i->dType == TYPE_U32 && imm0.isPow2()) {
         i->op = OP_SHR;
         i->setSrc(1, bld.mkImm(util_logbase2(imm0.reg.data.u32)));
      } else
      if (i->dType == TYPE_U32) {
         Instruction *mul;
         Value *tA, *tB;
         const uint32_t d = imm0.reg.data.u32;
         uint32_t m;
         int r, s;
         uint32_t l = util_logbase2(d);
         if (((uint32_t)1 << l) < d)
            ++l;
         m = (((uint64_t)1 << 32) * (((uint64_t)1 << l) - d)) / d + 1;
         r = l ? 1 : 0;
         s = l ? (l - 1) : 0;

         tA = bld.getSSA();
         tB = bld.getSSA();
         mul = bld.mkOp2(OP_MUL, TYPE_U32, tA, i->getSrc(0),
                         bld.loadImm(NULL, m));
         mul->subOp = NV50_IR_SUBOP_MUL_HIGH;
         bld.mkOp2(OP_SUB, TYPE_U32, tB, i->getSrc(0), tA);
         tA = bld.getSSA();
         if (r)
            bld.mkOp2(OP_SHR, TYPE_U32, tA, tB, bld.mkImm(r));
         else
            tA = tB;
         tB = s ? bld.getSSA() : i->getDef(0);
         newi = bld.mkOp2(OP_ADD, TYPE_U32, tB, mul->getDef(0), tA);
         if (s)
            bld.mkOp2(OP_SHR, TYPE_U32, i->getDef(0), tB, bld.mkImm(s));

         delete_Instruction(prog, i);
         deleted = true;
      } else
      if (imm0.reg.data.s32 == -1) {
         i->op = OP_NEG;
         i->setSrc(1, NULL);
      } else {
         LValue *tA, *tB;
         LValue *tD;
         const int32_t d = imm0.reg.data.s32;
         int32_t m;
         int32_t l = util_logbase2(static_cast<unsigned>(abs(d)));
         if ((1 << l) < abs(d))
            ++l;
         if (!l)
            l = 1;
         m = ((uint64_t)1 << (32 + l - 1)) / abs(d) + 1 - ((uint64_t)1 << 32);

         tA = bld.getSSA();
         tB = bld.getSSA();
         bld.mkOp3(OP_MAD, TYPE_S32, tA, i->getSrc(0), bld.loadImm(NULL, m),
                   i->getSrc(0))->subOp = NV50_IR_SUBOP_MUL_HIGH;
         if (l > 1)
            bld.mkOp2(OP_SHR, TYPE_S32, tB, tA, bld.mkImm(l - 1));
         else
            tB = tA;
         tA = bld.getSSA();
         bld.mkCmp(OP_SET, CC_LT, TYPE_S32, tA, TYPE_S32, i->getSrc(0), bld.mkImm(0));
         tD = (d < 0) ? bld.getSSA() : i->getDef(0)->asLValue();
         newi = bld.mkOp2(OP_SUB, TYPE_U32, tD, tB, tA);
         if (d < 0)
            bld.mkOp1(OP_NEG, TYPE_S32, i->getDef(0), tB);

         delete_Instruction(prog, i);
         deleted = true;
      }
      break;

   case OP_MOD:
      if (s == 1 && imm0.isPow2()) {
         bld.setPosition(i, false);
         if (i->sType == TYPE_U32) {
            i->op = OP_AND;
            i->setSrc(1, bld.loadImm(NULL, imm0.reg.data.u32 - 1));
         } else if (i->sType == TYPE_S32) {
            // Do it on the absolute value of the input, and then restore the
            // sign. The only odd case is MIN_INT, but that should work out
            // as well, since MIN_INT mod any power of 2 is 0.
            //
            // Technically we don't have to do any of this since MOD is
            // undefined with negative arguments in GLSL, but this seems like
            // the nice thing to do.
            Value *abs = bld.mkOp1v(OP_ABS, TYPE_S32, bld.getSSA(), i->getSrc(0));
            Value *neg, *v1, *v2;
            bld.mkCmp(OP_SET, CC_LT, TYPE_S32,
                      (neg = bld.getSSA(1, prog->getTarget()->nativeFile(FILE_PREDICATE))),
                      TYPE_S32, i->getSrc(0), bld.loadImm(NULL, 0));
            Value *mod = bld.mkOp2v(OP_AND, TYPE_U32, bld.getSSA(), abs,
                                    bld.loadImm(NULL, imm0.reg.data.u32 - 1));
            bld.mkOp1(OP_NEG, TYPE_S32, (v1 = bld.getSSA()), mod)
               ->setPredicate(CC_P, neg);
            bld.mkOp1(OP_MOV, TYPE_S32, (v2 = bld.getSSA()), mod)
               ->setPredicate(CC_NOT_P, neg);
            newi = bld.mkOp2(OP_UNION, TYPE_S32, i->getDef(0), v1, v2);

            delete_Instruction(prog, i);
            deleted = true;
         }
      } else if (s == 1) {
         // In this case, we still want the optimized lowering that we get
         // from having division by an immediate.
         //
         // a % b == a - (a/b) * b
         bld.setPosition(i, false);
         Value *div = bld.mkOp2v(OP_DIV, i->sType, bld.getSSA(),
                                 i->getSrc(0), i->getSrc(1));
         newi = bld.mkOp2(OP_ADD, i->sType, i->getDef(0), i->getSrc(0),
                          bld.mkOp2v(OP_MUL, i->sType, bld.getSSA(), div, i->getSrc(1)));
         // TODO: Check that target supports this. In this case, we know that
         // all backends do.
         newi->src(1).mod = Modifier(NV50_IR_MOD_NEG);

         delete_Instruction(prog, i);
         deleted = true;
      }
      break;

   case OP_SET: // TODO: SET_AND,OR,XOR
   {
      /* This optimizes the case where the output of a set is being compared
       * to zero. Since the set can only produce 0/-1 (int) or 0/1 (float), we
       * can be a lot cleverer in our comparison.
       */
      CmpInstruction *si = findOriginForTestWithZero(i->getSrc(t));
      CondCode cc, ccZ;
      if (imm0.reg.data.u32 != 0 || !si)
         return false;
      cc = si->setCond;
      ccZ = (CondCode)((unsigned int)i->asCmp()->setCond & ~CC_U);
      // We do everything assuming var (cmp) 0, reverse the condition if 0 is
      // first.
      if (s == 0)
         ccZ = reverseCondCode(ccZ);
      // If there is a negative modifier, we need to undo that, by flipping
      // the comparison to zero.
      if (i->src(t).mod.neg())
         ccZ = reverseCondCode(ccZ);
      // If this is a signed comparison, we expect the input to be a regular
      // boolean, i.e. 0/-1. However the rest of the logic assumes that true
      // is positive, so just flip the sign.
      if (i->sType == TYPE_S32) {
         assert(!isFloatType(si->dType));
         ccZ = reverseCondCode(ccZ);
      }
      // uam: a SET_AND / OR / XOR result is only taken as it is: inverting its condition does not invert the
      // predicate it combines with (!(a || p) became !a || p), and always true / false conditions would still
      // combine with it
      if (si->op != OP_SET && ccZ != CC_GT && ccZ != CC_NE)
         return false;
      switch (ccZ) {
      case CC_LT: cc = CC_FL; break; // bool < 0 -- this is never true
      case CC_GE: cc = CC_TR; break; // bool >= 0 -- this is always true
      case CC_EQ: cc = inverseCondCode(cc); break; // bool == 0 -- !bool
      case CC_LE: cc = inverseCondCode(cc); break; // bool <= 0 -- !bool
      case CC_GT: break; // bool > 0 -- bool
      case CC_NE: break; // bool != 0 -- bool
      default:
         return false;
      }

      // Update the condition of this SET to be identical to the origin set,
      // but with the updated condition code. The original SET should get
      // DCE'd, ideally.
      i->op = si->op;
      i->asCmp()->setCond = cc;
      i->setSrc(0, si->src(0));
      i->setSrc(1, si->src(1));
      if (si->srcExists(2))
         i->setSrc(2, si->src(2));
      i->sType = si->sType;
   }
      break;

   case OP_AND:
   {
      Instruction *src = i->getSrc(t)->getInsn();
      ImmediateValue imm1;
      if (imm0.reg.data.u32 == 0) {
         i->op = OP_MOV;
         i->setSrc(0, new_ImmediateValue(prog, 0u));
         i->src(0).mod = Modifier(0);
         i->setSrc(1, NULL);
      } else if (imm0.reg.data.u32 == ~0U) {
         i->op = i->src(t).mod.getOp();
         if (t) {
            i->setSrc(0, i->getSrc(t));
            i->src(0).mod = i->src(t).mod;
         }
         i->setSrc(1, NULL);
      } else if (i->src(t).mod == Modifier(0) && typeSizeof(i->dType) == 4 && !isFloatType(i->dType) &&
                 util_is_power_of_two_or_zero(~imm0.reg.data.u32 + 1) &&
                 util_last_bit(~imm0.reg.data.u32) <= knownLowZeroBits(i->getSrc(t), 0)) {
         // uam: the mask only clears low bits that are already zero
         i->op = OP_MOV;
         i->setSrc(s, NULL);
         if (t) {
            i->setSrc(0, i->getSrc(t));
            i->setSrc(t, NULL);
         }
      } else if (src && src->asCmp()) {
         CmpInstruction *cmp = src->asCmp();
         if (!cmp || cmp->op == OP_SLCT || cmp->getDef(0)->refCount() > 1)
            return false;
         if (!prog->getTarget()->isOpSupported(cmp->op, TYPE_F32))
            return false;
         if (imm0.reg.data.f32 != 1.0)
            return false;
         if (cmp->dType != TYPE_U32)
            return false;

         cmp->dType = TYPE_F32;
         if (i->src(t).mod != Modifier(0)) {
            assert(i->src(t).mod == Modifier(NV50_IR_MOD_NOT));
            i->src(t).mod = Modifier(0);
            cmp->setCond = inverseCondCode(cmp->setCond);
         }
         i->op = OP_MOV;
         i->setSrc(s, NULL);
         if (t) {
            i->setSrc(0, i->getSrc(t));
            i->setSrc(t, NULL);
         }
      } else if (prog->getTarget()->isOpSupported(OP_EXTBF, TYPE_U32) &&
                 src->op == OP_SHR &&
                 src->src(1).getImmediate(imm1) &&
                 i->src(t).mod == Modifier(0) &&
                 util_is_power_of_two_or_zero(imm0.reg.data.u32 + 1) &&
                 // uam: past bit 31 an arithmetic shift brings in copies of the sign, the unsigned extract zeros
                 (!isSignedType(src->sType) ||
                  util_last_bit(imm0.reg.data.u32) + (imm1.reg.data.u32 & 31) <= 32)) {
         // low byte = offset, high byte = width
         uint32_t ext = (util_last_bit(imm0.reg.data.u32) << 8) | imm1.reg.data.u32;
         i->op = OP_EXTBF;
         i->setSrc(0, src->getSrc(0));
         i->setSrc(1, new_ImmediateValue(prog, ext));
      } else if (src->op == OP_SHL &&
                 src->src(1).getImmediate(imm1) &&
                 i->src(t).mod == Modifier(0) &&
                 util_is_power_of_two_or_zero(~imm0.reg.data.u32 + 1) &&
                 util_last_bit(~imm0.reg.data.u32) <= imm1.reg.data.u32) {
         i->op = OP_MOV;
         i->setSrc(s, NULL);
         if (t) {
            i->setSrc(0, i->getSrc(t));
            i->setSrc(t, NULL);
         }
      }
   }
      break;

   case OP_SHL:
   {
      if (s != 1 || i->src(0).mod != Modifier(0))
         break;
      // try to concatenate shifts
      Instruction *si = i->getSrc(0)->getInsn();
      if (!si)
         break;
      ImmediateValue imm1;
      switch (si->op) {
      case OP_SHL:
         if (si->src(1).getImmediate(imm1)) {
            bld.setPosition(i, false);
            i->setSrc(0, si->getSrc(0));
            i->setSrc(1, bld.loadImm(NULL, imm0.reg.data.u32 + imm1.reg.data.u32));
         }
         break;
      case OP_SHR:
         if (si->src(1).getImmediate(imm1) && imm0.reg.data.u32 == imm1.reg.data.u32) {
            bld.setPosition(i, false);
            i->setSrc(0, si->getSrc(0));
            if (knownLowZeroBits(si->getSrc(0), 0) >= (int)imm0.reg.data.u32) {
               // uam: (x >> n) << n of a value whose low n bits are zero is x
               i->op = OP_MOV;
               i->setSrc(1, NULL);
            } else {
               i->op = OP_AND;
               i->setSrc(1, bld.loadImm(NULL, ~((1 << imm0.reg.data.u32) - 1)));
            }
         }
         break;
      case OP_MUL:
         int muls;
         if (isFloatType(si->dType))
            return false;
         if (si->src(1).getImmediate(imm1))
            muls = 1;
         else if (si->src(0).getImmediate(imm1))
            muls = 0;
         else
            return false;

         bld.setPosition(i, false);
         i->op = OP_MUL;
         i->setSrc(0, si->getSrc(!muls));
         i->setSrc(1, bld.loadImm(NULL, imm1.reg.data.u32 << imm0.reg.data.u32));
         break;
      case OP_SUB:
      case OP_ADD:
         int adds;
         if (isFloatType(si->dType))
            return false;
         if (si->op != OP_SUB && si->src(0).getImmediate(imm1))
            adds = 0;
         else if (si->src(1).getImmediate(imm1))
            adds = 1;
         else
            return false;
         if (si->src(!adds).mod != Modifier(0))
            return false;
         // SHL(ADD(x, y), z) = ADD(SHL(x, z), SHL(y, z))

         // This is more operations, but if one of x, y is an immediate, then
         // we can get a situation where (a) we can use ISCADD, or (b)
         // propagate the add bit into an indirect load.
         bld.setPosition(i, false);
         i->op = si->op;
         i->setSrc(adds, bld.loadImm(NULL, imm1.reg.data.u32 << imm0.reg.data.u32));
         i->setSrc(!adds, bld.mkOp2v(OP_SHL, i->dType,
                                     bld.getSSA(i->def(0).getSize(), i->def(0).getFile()),
                                     si->getSrc(!adds),
                                     bld.mkImm(imm0.reg.data.u32)));
         break;
      default:
         return false;
      }
   }
      break;

   case OP_ABS:
   case OP_NEG:
   case OP_SAT:
   case OP_LG2:
   case OP_RCP:
   case OP_SQRT:
   case OP_RSQ:
   case OP_PRESIN:
   case OP_SIN:
   case OP_COS:
   case OP_PREEX2:
   case OP_EX2:
      unary(i, imm0);
      break;
   case OP_BFIND: {
      int32_t res;
      switch (i->dType) {
      case TYPE_S32: res = util_last_bit_signed(imm0.reg.data.s32) - 1; break;
      case TYPE_U32: res = util_last_bit(imm0.reg.data.u32) - 1; break;
      default:
         return false;
      }
      if (i->subOp == NV50_IR_SUBOP_BFIND_SAMT && res >= 0)
         res = 31 - res;
      bld.setPosition(i, false); /* make sure bld is init'ed */
      i->setSrc(0, bld.mkImm(res));
      i->setSrc(1, NULL);
      i->op = OP_MOV;
      i->subOp = 0;
      break;
   }
   case OP_POPCNT: {
      // Only deal with 1-arg POPCNT here
      if (i->srcExists(1))
         break;
      uint32_t res = util_bitcount(imm0.reg.data.u32);
      i->setSrc(0, new_ImmediateValue(i->bb->getProgram(), res));
      i->setSrc(1, NULL);
      i->op = OP_MOV;
      break;
   }
   case OP_CVT: {
      Storage res;

      // TODO: handle 64-bit values properly
      if (typeSizeof(i->dType) == 8 || typeSizeof(i->sType) == 8)
         return false;

      // TODO: handle single byte/word extractions
      if (i->subOp)
         return false;

      bld.setPosition(i, true); /* make sure bld is init'ed */

#define CASE(type, dst, fmin, fmax, imin, imax, umin, umax) \
   case type: \
      switch (i->sType) { \
      case TYPE_F64: \
         res.data.dst = cvtFloatToInt(imm0.reg.data.f64, i->rnd, fmin, fmax); \
         break; \
      case TYPE_F32: \
         res.data.dst = cvtFloatToInt(imm0.reg.data.f32, i->rnd, fmin, fmax); \
         break; \
      case TYPE_S32: \
         res.data.dst = i->saturate ? \
                        CLAMP(imm0.reg.data.s32, imin, imax) : \
                        imm0.reg.data.s32; \
         break; \
      case TYPE_U32: \
         res.data.dst = i->saturate ? \
                        CLAMP(imm0.reg.data.u32, umin, umax) : \
                        imm0.reg.data.u32; \
         break; \
      case TYPE_S16: \
         res.data.dst = i->saturate ? \
                        CLAMP(imm0.reg.data.s16, imin, imax) : \
                        imm0.reg.data.s16; \
         break; \
      case TYPE_U16: \
         res.data.dst = i->saturate ? \
                        CLAMP(imm0.reg.data.u16, umin, umax) : \
                        imm0.reg.data.u16; \
         break; \
      default: return false; \
      } \
      i->setSrc(0, bld.mkImm(res.data.dst)); \
      break

      switch(i->dType) {
      CASE(TYPE_U16, u16, 0, UINT16_MAX, 0, UINT16_MAX, 0, UINT16_MAX);
      CASE(TYPE_S16, s16, INT16_MIN, INT16_MAX, INT16_MIN, INT16_MAX, 0, INT16_MAX);
      CASE(TYPE_U32, u32, 0, UINT32_MAX, 0, INT32_MAX, 0, UINT32_MAX);
      CASE(TYPE_S32, s32, INT32_MIN, INT32_MAX, INT32_MIN, INT32_MAX, 0, INT32_MAX);
      case TYPE_F32:
         switch (i->sType) {
         case TYPE_F64:
            res.data.f32 = i->saturate ?
               CLAMP(cvtRoundToInt(imm0.reg.data.f64, i->rnd, true), 0.0f, 1.0f) :
               cvtRoundToInt(imm0.reg.data.f64, i->rnd, true);
            break;
         case TYPE_F32:
            res.data.f32 = i->saturate ?
               CLAMP(cvtRoundToInt(imm0.reg.data.f32, i->rnd, true), 0.0f, 1.0f) :
               cvtRoundToInt(imm0.reg.data.f32, i->rnd, true);
            break;
         case TYPE_U16: res.data.f32 = (float) imm0.reg.data.u16; break;
         case TYPE_U32: res.data.f32 = (float) imm0.reg.data.u32; break;
         case TYPE_S16: res.data.f32 = (float) imm0.reg.data.s16; break;
         case TYPE_S32: res.data.f32 = (float) imm0.reg.data.s32; break;
         default:
            return false;
         }
         i->setSrc(0, bld.mkImm(res.data.f32));
         break;
      case TYPE_F64:
         switch (i->sType) {
         case TYPE_F64:
            res.data.f64 = i->saturate ?
               CLAMP(imm0.reg.data.f64, 0.0f, 1.0f) :
               imm0.reg.data.f64;
            break;
         case TYPE_F32:
            res.data.f64 = i->saturate ?
               CLAMP(imm0.reg.data.f32, 0.0f, 1.0f) :
               imm0.reg.data.f32;
            break;
         case TYPE_U16: res.data.f64 = (double) imm0.reg.data.u16; break;
         case TYPE_U32: res.data.f64 = (double) imm0.reg.data.u32; break;
         case TYPE_S16: res.data.f64 = (double) imm0.reg.data.s16; break;
         case TYPE_S32: res.data.f64 = (double) imm0.reg.data.s32; break;
         default:
            return false;
         }
         i->setSrc(0, bld.mkImm(res.data.f64));
         break;
      default:
         return false;
      }
#undef CASE

      i->setType(i->dType); /* Remove i->sType, which we don't need anymore */
      i->op = OP_MOV;
      i->saturate = 0;
      i->src(0).mod = Modifier(0); /* Clear the already applied modifier */
      break;
   }
   default:
      return false;
   }

   // This can get left behind some of the optimizations which simplify
   // saturatable values.
   if (newi->op == OP_MOV && newi->saturate) {
      ImmediateValue tmp;
      newi->saturate = 0;
      newi->op = OP_SAT;
      if (newi->src(0).getImmediate(tmp))
         unary(newi, tmp);
   }

   if (newi->op != op)
      foldCount++;
   return deleted;
}

// =============================================================================

// Merge modifier operations (ABS, NEG, NOT) into ValueRefs where allowed.
class ModifierFolding : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

bool
ModifierFolding::visit(BasicBlock *bb)
{
   const Target *target = prog->getTarget();

   Instruction *i, *next, *mi;
   Modifier mod;

   for (i = bb->getEntry(); i; i = next) {
      next = i->next;

      if (0 && i->op == OP_SUB) {
         // turn "sub" into "add neg" (do we really want this ?)
         i->op = OP_ADD;
         i->src(0).mod = i->src(0).mod ^ Modifier(NV50_IR_MOD_NEG);
      }

      for (int s = 0; s < 3 && i->srcExists(s); ++s) {
         mi = i->getSrc(s)->getInsn();
         if (!mi ||
             mi->predSrc >= 0 || mi->getDef(0)->refCount() > 8)
            continue;
         if (i->sType == TYPE_U32 && mi->dType == TYPE_S32) {
            if ((i->op != OP_ADD &&
                 i->op != OP_MUL) ||
                (mi->op != OP_ABS &&
                 mi->op != OP_NEG))
               continue;
         } else
         if (i->sType != mi->dType) {
            continue;
         }
         if ((mod = Modifier(mi->op)) == Modifier(0))
            continue;
         mod *= mi->src(0).mod;

         const operation oldOp = i->op;
         if ((i->op == OP_ABS) || i->src(s).mod.abs()) {
            // abs neg [abs] = abs
            mod = mod & Modifier(~(NV50_IR_MOD_NEG | NV50_IR_MOD_ABS));
         } else
         if ((i->op == OP_NEG) && mod.neg()) {
            assert(s == 0);
            // neg as both opcode and modifier on same insn is prohibited
            // neg neg abs = abs, neg neg = identity
            mod = mod & Modifier(~NV50_IR_MOD_NEG);
            i->op = mod.getOp();
            mod = mod & Modifier(~NV50_IR_MOD_ABS);
            if (mod == Modifier(0))
               i->op = OP_MOV;
         }

         // uam: neg neg x has already become mov x above; when the target refuses the (empty) modifier, the
         // source must still be replaced, or the op change alone drops one of the negations (integer -(-x)
         // was -x)
         if (target->isModSupported(i, s, mod) || (i->op != oldOp && mod == Modifier(0))) {
            i->setSrc(s, mi->getSrc(0));
            i->src(s).mod *= mod;
         } else {
            i->op = oldOp;
         }
      }

      if (i->op == OP_SAT) {
         mi = i->getSrc(0)->getInsn();
         if (mi &&
             mi->getDef(0)->refCount() <= 1 && target->isSatSupported(mi)) {
            mi->saturate = 1;
            mi->setDef(0, i->getDef(0));
            delete_Instruction(prog, i);
         }
      }
   }

   return true;
}

// =============================================================================

// MUL + ADD -> MAD/FMA
// MIN/MAX(a, a) -> a, etc.
// SLCT(a, b, const) -> cc(const) ? a : b
// RCP(RCP(a)) -> a
// MUL(MUL(a, b), const) -> MUL_Xconst(a, b)
// EXTBF(RDSV(COMBINED_TID)) -> RDSV(TID)
class AlgebraicOpt : public Pass
{
private:
   virtual bool visit(BasicBlock *);

   void handleABS(Instruction *);
   bool handleADD(Instruction *);
   bool tryADDToMADOrSAD(Instruction *, operation toOp);
   void handleMINMAX(Instruction *);
   void handleRCP(Instruction *);
   void handleSLCT(Instruction *);
   void handleLOGOP(Instruction *);
   void handleCVT_NEG(Instruction *);
   void handleCVT_CVT(Instruction *);
   void handleCVT_EXTBF(Instruction *);
   void handleSUCLAMP(Instruction *);
   void handleNEG(Instruction *);
   void handleEXTBF_RDSV(Instruction *);

   BuildUtil bld;
};

void
AlgebraicOpt::handleABS(Instruction *abs)
{
   Instruction *sub = abs->getSrc(0)->getInsn();
   DataType ty;
   if (!sub ||
       !prog->getTarget()->isOpSupported(OP_SAD, abs->dType))
      return;
   // expect not to have mods yet, if we do, bail
   if (sub->src(0).mod || sub->src(1).mod)
      return;
   // hidden conversion ?
   ty = intTypeToSigned(sub->dType);
   if (abs->dType != abs->sType || ty != abs->sType)
      return;

   if ((sub->op != OP_ADD && sub->op != OP_SUB) ||
       sub->src(0).getFile() != FILE_GPR || sub->src(0).mod ||
       sub->src(1).getFile() != FILE_GPR || sub->src(1).mod)
         return;

   Value *src0 = sub->getSrc(0);
   Value *src1 = sub->getSrc(1);

   if (sub->op == OP_ADD) {
      Instruction *neg = sub->getSrc(1)->getInsn();
      if (neg && neg->op != OP_NEG) {
         neg = sub->getSrc(0)->getInsn();
         src0 = sub->getSrc(1);
      }
      if (!neg || neg->op != OP_NEG ||
          neg->dType != neg->sType || neg->sType != ty)
         return;
      src1 = neg->getSrc(0);
   }

   // found ABS(SUB))
   abs->moveSources(1, 2); // move sources >=1 up by 2
   abs->op = OP_SAD;
   abs->setType(sub->dType);
   abs->setSrc(0, src0);
   abs->setSrc(1, src1);
   bld.setPosition(abs, false);
   abs->setSrc(2, bld.loadImm(bld.getSSA(typeSizeof(ty)), 0));
}

bool
AlgebraicOpt::handleADD(Instruction *add)
{
   Value *src0 = add->getSrc(0);
   Value *src1 = add->getSrc(1);

   if (src0->reg.file != FILE_GPR || src1->reg.file != FILE_GPR)
      return false;

   bool changed = false;
   // we can't optimize to MAD if the add is precise
   if (!add->precise && prog->getTarget()->isOpSupported(OP_MAD, add->dType))
      changed = tryADDToMADOrSAD(add, OP_MAD);
   if (!changed && prog->getTarget()->isOpSupported(OP_SAD, add->dType))
      changed = tryADDToMADOrSAD(add, OP_SAD);
   return changed;
}

// ADD(SAD(a,b,0), c) -> SAD(a,b,c)
// ADD(MUL(a,b), c) -> MAD(a,b,c)
bool
AlgebraicOpt::tryADDToMADOrSAD(Instruction *add, operation toOp)
{
   Value *src0 = add->getSrc(0);
   Value *src1 = add->getSrc(1);
   Value *src;
   int s;
   const operation srcOp = toOp == OP_SAD ? OP_SAD : OP_MUL;
   const Modifier modBad = Modifier(~((toOp == OP_MAD) ? NV50_IR_MOD_NEG : 0));
   Modifier mod[4];

   if (src0->refCount() == 1 &&
       src0->getUniqueInsn() && src0->getUniqueInsn()->op == srcOp)
      s = 0;
   else
   if (src1->refCount() == 1 &&
       src1->getUniqueInsn() && src1->getUniqueInsn()->op == srcOp)
      s = 1;
   else
      return false;

   src = add->getSrc(s);

   if (src->getUniqueInsn() && src->getUniqueInsn()->bb != add->bb)
      return false;

   if (src->getInsn()->saturate || src->getInsn()->postFactor ||
       src->getInsn()->dnz || src->getInsn()->precise)
      return false;

   if (toOp == OP_SAD) {
      ImmediateValue imm;
      if (!src->getInsn()->src(2).getImmediate(imm))
         return false;
      if (!imm.isInteger(0))
         return false;
   }

   if (typeSizeof(add->dType) != typeSizeof(src->getInsn()->dType) ||
       isFloatType(add->dType) != isFloatType(src->getInsn()->dType))
      return false;

   mod[0] = add->src(0).mod;
   mod[1] = add->src(1).mod;
   mod[2] = src->getUniqueInsn()->src(0).mod;
   mod[3] = src->getUniqueInsn()->src(1).mod;

   if (((mod[0] | mod[1]) | (mod[2] | mod[3])) & modBad)
      return false;

   add->op = toOp;
   add->subOp = src->getInsn()->subOp; // potentially mul-high
   add->dnz = src->getInsn()->dnz;
   add->dType = src->getInsn()->dType; // sign matters for imad hi
   add->sType = src->getInsn()->sType;

   add->setSrc(2, add->src(s ? 0 : 1));

   add->setSrc(0, src->getInsn()->getSrc(0));
   add->src(0).mod = mod[2] ^ mod[s];
   add->setSrc(1, src->getInsn()->getSrc(1));
   add->src(1).mod = mod[3];

   return true;
}

void
AlgebraicOpt::handleMINMAX(Instruction *minmax)
{
   Value *src0 = minmax->getSrc(0);
   Value *src1 = minmax->getSrc(1);

   if (src0 != src1 || src0->reg.file != FILE_GPR)
      return;
   if (minmax->src(0).mod == minmax->src(1).mod) {
      if (minmax->def(0).mayReplace(minmax->src(0))) {
         minmax->def(0).replace(minmax->src(0), false);
         delete_Instruction(prog, minmax);
      } else {
         minmax->op = OP_CVT;
         minmax->setSrc(1, NULL);
      }
   } else {
      // TODO:
      // min(x, -x) = -abs(x)
      // min(x, -abs(x)) = -abs(x)
      // min(x, abs(x)) = x
      // max(x, -abs(x)) = x
      // max(x, abs(x)) = abs(x)
      // max(x, -x) = abs(x)
   }
}

// rcp(rcp(a)) = a
// rcp(sqrt(a)) = rsq(a)
void
AlgebraicOpt::handleRCP(Instruction *rcp)
{
   Instruction *si = rcp->getSrc(0)->getUniqueInsn();

   if (!si)
      return;

   if (si->op == OP_RCP) {
      Modifier mod = rcp->src(0).mod * si->src(0).mod;
      rcp->op = mod.getOp();
      rcp->setSrc(0, si->getSrc(0));
   } else if (si->op == OP_SQRT) {
      rcp->op = OP_RSQ;
      rcp->setSrc(0, si->getSrc(0));
      rcp->src(0).mod = rcp->src(0).mod * si->src(0).mod;
   }
}

void
AlgebraicOpt::handleSLCT(Instruction *slct)
{
   if (slct->getSrc(2)->reg.file == FILE_IMMEDIATE) {
      if (slct->getSrc(2)->asImm()->compare(slct->asCmp()->setCond, 0.0f))
         slct->setSrc(0, slct->getSrc(1));
   } else
   if (slct->getSrc(0) != slct->getSrc(1)) {
      return;
   }
   slct->op = OP_MOV;
   slct->setSrc(1, NULL);
   slct->setSrc(2, NULL);
}

void
AlgebraicOpt::handleLOGOP(Instruction *logop)
{
   Value *src0 = logop->getSrc(0);
   Value *src1 = logop->getSrc(1);

   if (src0->reg.file != FILE_GPR || src1->reg.file != FILE_GPR)
      return;

   if (src0 == src1) {
      if ((logop->op == OP_AND || logop->op == OP_OR) &&
          logop->def(0).mayReplace(logop->src(0))) {
         logop->def(0).replace(logop->src(0), false);
         delete_Instruction(prog, logop);
      }
   } else {
      // try AND(SET, SET) -> SET_AND(SET)
      Instruction *set0 = src0->getInsn();
      Instruction *set1 = src1->getInsn();

      if (!set0 || set0->fixed || !set1 || set1->fixed)
         return;
      if (set1->op != OP_SET) {
         Instruction *xchg = set0;
         set0 = set1;
         set1 = xchg;
         if (set1->op != OP_SET)
            return;
      }
      operation redOp = (logop->op == OP_AND ? OP_SET_AND :
                         logop->op == OP_XOR ? OP_SET_XOR : OP_SET_OR);
      if (!prog->getTarget()->isOpSupported(redOp, set1->sType))
         return;
      if (set0->op != OP_SET &&
          set0->op != OP_SET_AND &&
          set0->op != OP_SET_OR &&
          set0->op != OP_SET_XOR)
         return;
      if (set0->getDef(0)->refCount() > 1 &&
          set1->getDef(0)->refCount() > 1)
         return;
      if (set0->getPredicate() || set1->getPredicate())
         return;
      // check that they don't source each other
      for (int s = 0; s < 2; ++s)
         if (set0->getSrc(s) == set1->getDef(0) ||
             set1->getSrc(s) == set0->getDef(0))
            return;

      set0 = cloneForward(func, set0);
      set1 = cloneShallow(func, set1);
      logop->bb->insertAfter(logop, set1);
      logop->bb->insertAfter(logop, set0);

      set0->dType = TYPE_U8;
      set0->getDef(0)->reg.file = FILE_PREDICATE;
      set0->getDef(0)->reg.size = 1;
      set1->setSrc(2, set0->getDef(0));
      set1->op = redOp;
      set1->setDef(0, logop->getDef(0));
      delete_Instruction(prog, logop);
   }
}

// F2I(NEG(SET with result 1.0f/0.0f)) -> SET with result -1/0
// nv50:
//  F2I(NEG(I2F(ABS(SET))))
void
AlgebraicOpt::handleCVT_NEG(Instruction *cvt)
{
   Instruction *insn = cvt->getSrc(0)->getInsn();
   if (cvt->sType != TYPE_F32 ||
       cvt->dType != TYPE_S32 || cvt->src(0).mod != Modifier(0))
      return;
   if (!insn || insn->op != OP_NEG || insn->dType != TYPE_F32)
      return;
   if (insn->src(0).mod != Modifier(0))
      return;
   insn = insn->getSrc(0)->getInsn();

   // check for nv50 SET(-1,0) -> SET(1.0f/0.0f) chain and nvc0's f32 SET
   if (insn && insn->op == OP_CVT &&
       insn->dType == TYPE_F32 &&
       insn->sType == TYPE_S32) {
      insn = insn->getSrc(0)->getInsn();
      if (!insn || insn->op != OP_ABS || insn->sType != TYPE_S32 ||
          insn->src(0).mod)
         return;
      insn = insn->getSrc(0)->getInsn();
      if (!insn || insn->op != OP_SET || insn->dType != TYPE_U32)
         return;
   } else
   if (!insn || insn->op != OP_SET || insn->dType != TYPE_F32) {
      return;
   }

   Instruction *bset = cloneShallow(func, insn);
   bset->dType = TYPE_U32;
   bset->setDef(0, cvt->getDef(0));
   cvt->bb->insertAfter(cvt, bset);
   delete_Instruction(prog, cvt);
}

// F2I(TRUNC()) and so on can be expressed as a single CVT. If the earlier CVT
// does a type conversion, this becomes trickier as there might be range
// changes/etc. We could handle those in theory as long as the range was being
// reduced or kept the same.
void
AlgebraicOpt::handleCVT_CVT(Instruction *cvt)
{
   Instruction *insn = cvt->getSrc(0)->getInsn();

   if (!insn ||
       insn->saturate ||
       insn->subOp ||
       insn->dType != insn->sType ||
       insn->dType != cvt->sType)
      return;

   RoundMode rnd = insn->rnd;
   switch (insn->op) {
   case OP_CEIL:
      rnd = ROUND_PI;
      break;
   case OP_FLOOR:
      rnd = ROUND_MI;
      break;
   case OP_TRUNC:
      rnd = ROUND_ZI;
      break;
   case OP_CVT:
      break;
   default:
      return;
   }

   if (!isFloatType(cvt->dType) || !isFloatType(insn->sType))
      rnd = (RoundMode)(rnd & 3);

   cvt->rnd = rnd;
   cvt->setSrc(0, insn->getSrc(0));
   cvt->src(0).mod *= insn->src(0).mod;
   cvt->sType = insn->sType;
}

// Some shaders extract packed bytes out of words and convert them to
// e.g. float. The Fermi+ CVT instruction can extract those directly, as can
// nv50 for word sizes.
//
// CVT(EXTBF(x, byte/word))
// CVT(AND(bytemask, x))
// CVT(AND(bytemask, SHR(x, 8/16/24)))
// CVT(SHR(x, 16/24))
void
AlgebraicOpt::handleCVT_EXTBF(Instruction *cvt)
{
   Instruction *insn = cvt->getSrc(0)->getInsn();
   ImmediateValue imm;
   Value *arg = NULL;
   unsigned width, offset;
   if ((cvt->sType != TYPE_U32 && cvt->sType != TYPE_S32) || !insn)
      return;
   if (insn->op == OP_EXTBF && insn->src(1).getImmediate(imm)) {
      width = (imm.reg.data.u32 >> 8) & 0xff;
      offset = imm.reg.data.u32 & 0xff;
      arg = insn->getSrc(0);

      if (width != 8 && width != 16)
         return;
      if (width == 8 && offset & 0x7)
         return;
      if (width == 16 && offset & 0xf)
         return;
   } else if (insn->op == OP_AND) {
      int s;
      if (insn->src(0).getImmediate(imm))
         s = 0;
      else if (insn->src(1).getImmediate(imm))
         s = 1;
      else
         return;

      if (imm.reg.data.u32 == 0xff)
         width = 8;
      else if (imm.reg.data.u32 == 0xffff)
         width = 16;
      else
         return;

      arg = insn->getSrc(!s);
      Instruction *shift = arg->getInsn();
      offset = 0;
      if (shift && shift->op == OP_SHR &&
          shift->sType == cvt->sType &&
          shift->src(1).getImmediate(imm) &&
          ((width == 8 && (imm.reg.data.u32 & 0x7) == 0) ||
           (width == 16 && (imm.reg.data.u32 & 0xf) == 0))) {
         arg = shift->getSrc(0);
         offset = imm.reg.data.u32;
      }
      // We just AND'd the high bits away, which means this is effectively an
      // unsigned value.
      cvt->sType = TYPE_U32;
   } else if (insn->op == OP_SHR &&
              insn->sType == cvt->sType &&
              insn->src(1).getImmediate(imm)) {
      arg = insn->getSrc(0);
      if (imm.reg.data.u32 == 24) {
         width = 8;
         offset = 24;
      } else if (imm.reg.data.u32 == 16) {
         width = 16;
         offset = 16;
      } else {
         return;
      }
   }

   if (!arg)
      return;

   // Irrespective of what came earlier, we can undo a shift on the argument
   // by adjusting the offset.
   Instruction *shift = arg->getInsn();
   if (shift && shift->op == OP_SHL &&
       shift->src(1).getImmediate(imm) &&
       ((width == 8 && (imm.reg.data.u32 & 0x7) == 0) ||
        (width == 16 && (imm.reg.data.u32 & 0xf) == 0)) &&
       imm.reg.data.u32 <= offset) {
      arg = shift->getSrc(0);
      offset -= imm.reg.data.u32;
   }

   // The unpackSnorm lowering still leaves a few shifts behind, but it's too
   // annoying to detect them.

   if (width == 8) {
      cvt->sType = cvt->sType == TYPE_U32 ? TYPE_U8 : TYPE_S8;
   } else {
      assert(width == 16);
      cvt->sType = cvt->sType == TYPE_U32 ? TYPE_U16 : TYPE_S16;
   }
   cvt->setSrc(0, arg);
   cvt->subOp = offset >> 3;
}

// SUCLAMP dst, (ADD b imm), k, 0 -> SUCLAMP dst, b, k, imm (if imm fits s6)
void
AlgebraicOpt::handleSUCLAMP(Instruction *insn)
{
   ImmediateValue imm;
   int32_t val = insn->getSrc(2)->asImm()->reg.data.s32;
   int s;
   Instruction *add;

   assert(insn->srcExists(0) && insn->src(0).getFile() == FILE_GPR);

   // look for ADD (TODO: only count references by non-SUCLAMP)
   if (insn->getSrc(0)->refCount() > 1)
      return;
   add = insn->getSrc(0)->getInsn();
   if (!add || add->op != OP_ADD ||
       (add->dType != TYPE_U32 &&
        add->dType != TYPE_S32))
      return;

   // look for immediate
   for (s = 0; s < 2; ++s)
      if (add->src(s).getImmediate(imm))
         break;
   if (s >= 2)
      return;
   s = s ? 0 : 1;
   // determine if immediate fits
   val += imm.reg.data.s32;
   if (val > 31 || val < -32)
      return;
   // determine if other addend fits
   if (add->src(s).getFile() != FILE_GPR || add->src(s).mod != Modifier(0))
      return;

   bld.setPosition(insn, false); // make sure bld is init'ed
   // replace sources
   insn->setSrc(2, bld.mkImm(val));
   insn->setSrc(0, add->getSrc(s));
}

// NEG(AND(SET, 1)) -> SET
void
AlgebraicOpt::handleNEG(Instruction *i) {
   Instruction *src = i->getSrc(0)->getInsn();
   ImmediateValue imm;
   int b;

   if (isFloatType(i->sType) || !src || src->op != OP_AND)
      return;

   if (src->src(0).getImmediate(imm))
      b = 1;
   else if (src->src(1).getImmediate(imm))
      b = 0;
   else
      return;

   if (!imm.isInteger(1))
      return;

   Instruction *set = src->getSrc(b)->getInsn();
   if ((set->op == OP_SET || set->op == OP_SET_AND ||
       set->op == OP_SET_OR || set->op == OP_SET_XOR) &&
       !isFloatType(set->dType)) {
      i->def(0).replace(set->getDef(0), false);
   }
}

// EXTBF(RDSV(COMBINED_TID)) -> RDSV(TID)
void
AlgebraicOpt::handleEXTBF_RDSV(Instruction *i)
{
   Instruction *rdsv = i->getSrc(0)->getUniqueInsn();
   if (rdsv->op != OP_RDSV ||
       rdsv->getSrc(0)->asSym()->reg.data.sv.sv != SV_COMBINED_TID)
      return;
   // Avoid creating more RDSV instructions
   if (rdsv->getDef(0)->refCount() > 1)
      return;

   ImmediateValue imm;
   if (!i->src(1).getImmediate(imm))
      return;

   int index;
   if (imm.isInteger(0x1000))
      index = 0;
   else
   if (imm.isInteger(0x0a10))
      index = 1;
   else
   if (imm.isInteger(0x061a))
      index = 2;
   else
      return;

   bld.setPosition(i, false);

   i->op = OP_RDSV;
   i->setSrc(0, bld.mkSysVal(SV_TID, index));
   i->setSrc(1, NULL);
}

bool
AlgebraicOpt::visit(BasicBlock *bb)
{
   Instruction *next;
   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;
      switch (i->op) {
      case OP_ABS:
         handleABS(i);
         break;
      case OP_ADD:
         handleADD(i);
         break;
      case OP_RCP:
         handleRCP(i);
         break;
      case OP_MIN:
      case OP_MAX:
         handleMINMAX(i);
         break;
      case OP_SLCT:
         handleSLCT(i);
         break;
      case OP_AND:
      case OP_OR:
      case OP_XOR:
         handleLOGOP(i);
         break;
      case OP_CVT:
         handleCVT_NEG(i);
         handleCVT_CVT(i);
         if (prog->getTarget()->isOpSupported(OP_EXTBF, TYPE_U32))
             handleCVT_EXTBF(i);
         break;
      case OP_SUCLAMP:
         handleSUCLAMP(i);
         break;
      case OP_NEG:
         handleNEG(i);
         break;
      case OP_EXTBF:
         handleEXTBF_RDSV(i);
         break;
      default:
         break;
      }
   }

   return true;
}

// =============================================================================

// ADD(SHL(a, b), c) -> SHLADD(a, b, c)
// MUL(a, b) -> a few XMADs
// MAD/FMA(a, b, c) -> a few XMADs
class LateAlgebraicOpt : public Pass
{
private:
   virtual bool visit(Instruction *);

   void handleADD(Instruction *);
   void handleMULMAD(Instruction *);
   bool tryADDToSHLADD(Instruction *);
   bool tryRecombineShifts(Instruction *);
   bool tryRecombineSHLADD(Instruction *);
   void handleSHL(Instruction *);

   BuildUtil bld;
};

void
LateAlgebraicOpt::handleADD(Instruction *add)
{
   Value *src0 = add->getSrc(0);
   Value *src1 = add->getSrc(1);

   if (src0->reg.file != FILE_GPR || src1->reg.file != FILE_GPR)
      return;

   if (tryRecombineShifts(add))
      return;

   if (prog->getTarget()->isOpSupported(OP_SHLADD, add->dType))
      tryADDToSHLADD(add);
}

// the immediate shift of a 32-bit integer shift instruction without modifiers or flags, or -1
static int
plainShift(const Instruction *i, operation op)
{
   ImmediateValue imm;
   if (!i || i->op != op || typeSizeof(i->dType) != 4 || isFloatType(i->dType) || i->subOp || i->usesFlags() ||
       i->src(0).mod || i->predSrc >= 0 || !i->src(1).getImmediate(imm) || imm.reg.data.u32 > 31)
      return -1;
   return imm.reg.data.u32;
}

// uam: ADD(SHL(SHR(x, k), k + j), SHL(AND(x, 2^k - 1), j)) -> SHL(x, j), with SHL(.., 0) meaning no shift: the
// address of v[i >> 2][i & 3] (a vec4 array element's component picked at run time) is i * 4, not three
// instructions more. (x >> k) << k is x with its low k bits cleared, for a logical or an arithmetic shift.
// whether i takes the low k bits of x: AND(x, 2^k - 1), an unsigned extract of x's low k bits, or an unsigned
// extract of k bits at p of y when x is SHR(y, p)
static bool
takesLowBits(Instruction *i, int k, Value *x)
{
   ImmediateValue m;
   if (!i || !x || typeSizeof(i->dType) != 4 || i->usesFlags() || i->predSrc >= 0 || i->src(0).mod ||
       (i->srcExists(1) && i->src(1).mod))
      return false;
   if (i->op == OP_AND)
      return (i->src(1).getImmediate(m) && m.reg.data.u32 == (1u << k) - 1 && i->getSrc(0) == x) ||
             (i->src(0).getImmediate(m) && m.reg.data.u32 == (1u << k) - 1 && i->getSrc(1) == x);
   if (i->op != OP_EXTBF || isSignedType(i->dType) || i->subOp || !i->src(1).getImmediate(m) ||
       (m.reg.data.u32 >> 8) != (uint32_t)k)
      return false;
   const int p = m.reg.data.u32 & 0xff;
   if (p == 0)
      return i->getSrc(0) == x;
   Instruction *shr = x->getUniqueInsn();
   return plainShift(shr, OP_SHR) == p && shr->getSrc(0) == i->getSrc(0) && !isSignedType(shr->dType);
}

// uam: SHLADD(SHR(x, k), k + j, SHL(low k bits of x, j)) -> SHL(x, j), the SHLADD form of tryRecombineShifts
bool
LateAlgebraicOpt::tryRecombineSHLADD(Instruction *i)
{
   ImmediateValue s;
   if (i->usesFlags() || i->saturate || i->predSrc >= 0 || typeSizeof(i->dType) != 4 || i->src(0).mod ||
       i->src(2).mod || !i->src(1).getImmediate(s))
      return false;
   Instruction *shr = i->getSrc(0)->getUniqueInsn();
   const int k = plainShift(shr, OP_SHR);
   if (k <= 0)
      return false;
   Instruction *lo = i->getSrc(2)->getUniqueInsn();
   int j = 0;
   const int loShift = plainShift(lo, OP_SHL);
   if (loShift >= 0) {
      j = loShift;
      lo = lo->getSrc(0)->getUniqueInsn();
   }
   Value *x = shr->getSrc(0);
   if (!takesLowBits(lo, k, x) || (int)s.reg.data.u32 != k + j)
      return false;
   i->dType = i->sType = TYPE_U32;
   i->setSrc(2, NULL);
   i->setSrc(0, x);
   if (j) {
      i->op = OP_SHL;
      i->setSrc(1, new_ImmediateValue(prog, (uint32_t)j));
      handleSHL(i);
   } else {
      i->op = OP_MOV;
      i->setSrc(1, NULL);
   }
   return true;
}

bool
LateAlgebraicOpt::tryRecombineShifts(Instruction *add)
{
   if (add->saturate || add->usesFlags() || typeSizeof(add->dType) != 4 || isFloatType(add->dType) ||
       add->src(0).mod || add->src(1).mod || add->predSrc >= 0)
      return false;
   for (int s = 0; s < 2; ++s) {
      Instruction *hi = add->getSrc(s)->getUniqueInsn();
      Instruction *lo = add->getSrc(!s)->getUniqueInsn();
      const int hiShift = plainShift(hi, OP_SHL);
      if (hiShift < 0)
         continue;
      Instruction *shr = hi->getSrc(0)->getUniqueInsn();
      const int k = plainShift(shr, OP_SHR);
      if (k <= 0)
         continue;
      int j = 0;
      Instruction *andi = lo;
      const int loShift = plainShift(lo, OP_SHL);
      if (loShift >= 0) {
         j = loShift;
         andi = lo->getSrc(0)->getUniqueInsn();
      }
      Value *x = shr->getSrc(0);
      if (hiShift != k + j || !takesLowBits(andi, k, x))
         continue;
      if (j) {
         add->op = OP_SHL;
         add->setSrc(0, x);
         add->setSrc(1, new_ImmediateValue(prog, (uint32_t)j));
      } else {
         add->op = OP_MOV;
         add->setSrc(0, x);
         add->setSrc(1, NULL);
      }
      add->dType = add->sType = TYPE_U32;
      if (add->op == OP_SHL)
         handleSHL(add);
      return true;
   }
   return false;
}

// whether the low k bits of a 32-bit integer value are known to be zero
static bool
lowBitsZero(Value *v, int k, int depth)
{
   ImmediateValue imm;
   if (v->asImm())
      return (v->reg.data.u32 & ((1u << k) - 1)) == 0;
   Instruction *i = v->getUniqueInsn();
   if (!i || depth > 8 || i->predSrc >= 0 || typeSizeof(i->dType) != 4 || isFloatType(i->dType) ||
       i->src(0).mod || (i->srcExists(1) && i->src(1).mod))
      return false;
   switch (i->op) {
   case OP_SHL:
      return i->src(1).getImmediate(imm) && (int)imm.reg.data.u32 >= k;
   case OP_ADD:
   case OP_SUB:
      return !i->usesFlags() && !i->saturate && lowBitsZero(i->getSrc(0), k, depth + 1) &&
             lowBitsZero(i->getSrc(1), k, depth + 1);
   case OP_AND:
      return lowBitsZero(i->getSrc(0), k, depth + 1) || lowBitsZero(i->getSrc(1), k, depth + 1);
   case OP_SHLADD:
      return i->src(1).getImmediate(imm) && (int)imm.reg.data.u32 >= k && lowBitsZero(i->getSrc(2), k, depth + 1);
   case OP_MOV:
      return lowBitsZero(i->getSrc(0), k, depth + 1);
   default:
      return false;
   }
}

// uam: SHL(ADD(a, c), k) -> ADD(SHL(a, k), c << k), so that the constant can become a load's offset, and
// SHL(SHR(x, k), k) -> x when the low k bits of x are known to be zero (AND(x, ~(2^k - 1)) otherwise): the decompiled
// form of a byte address turned into a word index and back.
void
LateAlgebraicOpt::handleSHL(Instruction *shl)
{
   const int k = plainShift(shl, OP_SHL);
   if (k <= 0 || shl->saturate)
      return;
   Instruction *src = shl->getSrc(0)->getUniqueInsn();
   if (!src)
      return;
   ImmediateValue c;
   if (src->op == OP_ADD && typeSizeof(src->dType) == 4 && !isFloatType(src->dType) && !src->usesFlags() &&
       !src->saturate && src->predSrc < 0 && !src->src(0).mod && !src->src(1).mod) {
      int a = -1;
      if (src->src(1).getImmediate(c))
         a = 0;
      else if (src->src(0).getImmediate(c))
         a = 1;
      if (a >= 0) {
         bld.setPosition(shl, false);
         Instruction *t = bld.mkOp2(OP_SHL, TYPE_U32, bld.getSSA(), src->getSrc(a), bld.mkImm((uint32_t)k));
         handleSHL(t);
         shl->op = OP_ADD;
         shl->dType = shl->sType = TYPE_U32;
         shl->setSrc(0, t->getDef(0));
         shl->setSrc(1, bld.mkImm(c.reg.data.u32 << k));
         return;
      }
   }
   if (plainShift(src, OP_SHR) == k) {
      Value *x = src->getSrc(0);
      shl->dType = shl->sType = TYPE_U32;
      if (lowBitsZero(x, k, 0)) {
         shl->op = OP_MOV;
         shl->setSrc(0, x);
         shl->setSrc(1, NULL);
      } else {
         bld.setPosition(shl, false);
         shl->op = OP_AND;
         shl->setSrc(0, x);
         shl->setSrc(1, bld.mkImm(~((1u << k) - 1)));
      }
   }
}

// ADD(SHL(a, b), c) -> SHLADD(a, b, c)
bool
LateAlgebraicOpt::tryADDToSHLADD(Instruction *add)
{
   Value *src0 = add->getSrc(0);
   Value *src1 = add->getSrc(1);
   ImmediateValue imm;
   Instruction *shl;
   Value *src;
   int s;

   if (add->saturate || add->usesFlags() || typeSizeof(add->dType) == 8
       || isFloatType(add->dType))
      return false;

   if (src0->getUniqueInsn() && src0->getUniqueInsn()->op == OP_SHL)
      s = 0;
   else
   if (src1->getUniqueInsn() && src1->getUniqueInsn()->op == OP_SHL)
      s = 1;
   else
      return false;

   src = add->getSrc(s);
   shl = src->getUniqueInsn();

   if (shl->bb != add->bb || shl->usesFlags() || shl->subOp || shl->src(0).mod)
      return false;

   if (!shl->src(1).getImmediate(imm))
      return false;

   add->op = OP_SHLADD;
   add->setSrc(2, add->src(!s));
   // SHL can't have any modifiers, but the ADD source may have had
   // one. Preserve it.
   add->setSrc(0, shl->getSrc(0));
   if (s == 1)
      add->src(0).mod = add->src(1).mod;
   add->setSrc(1, new_ImmediateValue(shl->bb->getProgram(), imm.reg.data.u32));
   add->src(1).mod = Modifier(0);

   return true;
}

// MUL(a, b) -> a few XMADs
// MAD/FMA(a, b, c) -> a few XMADs
void
LateAlgebraicOpt::handleMULMAD(Instruction *i)
{
   // TODO: handle NV50_IR_SUBOP_MUL_HIGH
   if (!prog->getTarget()->isOpSupported(OP_XMAD, TYPE_U32))
      return;
   if (isFloatType(i->dType) || typeSizeof(i->dType) != 4)
      return;
   if (i->subOp || i->usesFlags() || i->flagsDef >= 0)
      return;

   assert(!i->src(0).mod);
   assert(!i->src(1).mod);
   assert(i->op == OP_MUL ? 1 : !i->src(2).mod);

   bld.setPosition(i, false);

   Value *a = i->getSrc(0);
   Value *b = i->getSrc(1);
   Value *c = i->op == OP_MUL ? bld.mkImm(0) : i->getSrc(2);

   Value *tmp0 = bld.getSSA();
   Value *tmp1 = bld.getSSA();

   Instruction *insn = bld.mkOp3(OP_XMAD, TYPE_U32, tmp0, b, a, c);
   insn->setPredicate(i->cc, i->getPredicate());

   insn = bld.mkOp3(OP_XMAD, TYPE_U32, tmp1, b, a, bld.mkImm(0));
   insn->setPredicate(i->cc, i->getPredicate());
   insn->subOp = NV50_IR_SUBOP_XMAD_MRG | NV50_IR_SUBOP_XMAD_H1(1);

   Value *pred = i->getPredicate();
   i->setPredicate(i->cc, NULL);

   i->op = OP_XMAD;
   i->setSrc(0, b);
   i->setSrc(1, tmp1);
   i->setSrc(2, tmp0);
   i->subOp = NV50_IR_SUBOP_XMAD_PSL | NV50_IR_SUBOP_XMAD_CBCC;
   i->subOp |= NV50_IR_SUBOP_XMAD_H1(0) | NV50_IR_SUBOP_XMAD_H1(1);

   i->setPredicate(i->cc, pred);
}

bool
LateAlgebraicOpt::visit(Instruction *i)
{
   switch (i->op) {
   case OP_ADD:
      handleADD(i);
      break;
   case OP_SHL:
      handleSHL(i);
      break;
   case OP_SHLADD:
      tryRecombineSHLADD(i);
      break;
   case OP_MUL:
   case OP_MAD:
   case OP_FMA:
      handleMULMAD(i);
      break;
   default:
      break;
   }

   return true;
}

// =============================================================================

// Split 64-bit MUL and MAD
class Split64BitOpPreRA : public Pass
{
private:
   virtual bool visit(BasicBlock *);
   void split64MulMad(Function *, Instruction *, DataType);

   BuildUtil bld;
};

bool
Split64BitOpPreRA::visit(BasicBlock *bb)
{
   Instruction *i, *next;
   Modifier mod;

   for (i = bb->getEntry(); i; i = next) {
      next = i->next;

      DataType hTy;
      switch (i->dType) {
      case TYPE_U64: hTy = TYPE_U32; break;
      case TYPE_S64: hTy = TYPE_S32; break;
      default:
         continue;
      }

      if (i->op == OP_MAD || i->op == OP_MUL)
         split64MulMad(func, i, hTy);
   }

   return true;
}

void
Split64BitOpPreRA::split64MulMad(Function *fn, Instruction *i, DataType hTy)
{
   assert(i->op == OP_MAD || i->op == OP_MUL);
   assert(!isFloatType(i->dType) && !isFloatType(i->sType));
   assert(typeSizeof(hTy) == 4);

   bld.setPosition(i, true);

   Value *zero = bld.mkImm(0u);
   Value *carry = bld.getSSA(1, FILE_FLAGS);

   // We want to compute `d = a * b (+ c)?`, where a, b, c and d are 64-bit
   // values (a, b and c might be 32-bit values), using 32-bit operations. This
   // gives the following operations:
   // * `d.low = low(a.low * b.low) (+ c.low)?`
   // * `d.high = low(a.high * b.low) + low(a.low * b.high)
   //           + high(a.low * b.low) (+ c.high)?`
   //
   // To compute the high bits, we can split in the following operations:
   // * `tmp1   = low(a.high * b.low) (+ c.high)?`
   // * `tmp2   = low(a.low * b.high) + tmp1`
   // * `d.high = high(a.low * b.low) + tmp2`
   //
   // mkSplit put lower bits at index 0 and higher bits at index 1

   Value *op1[2];
   if (i->getSrc(0)->reg.size == 8)
      bld.mkSplit(op1, 4, i->getSrc(0));
   else {
      op1[0] = i->getSrc(0);
      op1[1] = zero;
   }
   Value *op2[2];
   if (i->getSrc(1)->reg.size == 8)
      bld.mkSplit(op2, 4, i->getSrc(1));
   else {
      op2[0] = i->getSrc(1);
      op2[1] = zero;
   }

   Value *op3[2] = { NULL, NULL };
   if (i->op == OP_MAD) {
      if (i->getSrc(2)->reg.size == 8)
         bld.mkSplit(op3, 4, i->getSrc(2));
      else {
         op3[0] = i->getSrc(2);
         op3[1] = zero;
      }
   }

   Value *tmpRes1Hi = bld.getSSA();
   if (i->op == OP_MAD)
      bld.mkOp3(OP_MAD, hTy, tmpRes1Hi, op1[1], op2[0], op3[1]);
   else
      bld.mkOp2(OP_MUL, hTy, tmpRes1Hi, op1[1], op2[0]);

   Value *tmpRes2Hi = bld.mkOp3v(OP_MAD, hTy, bld.getSSA(), op1[0], op2[1], tmpRes1Hi);

   Value *def[2] = { bld.getSSA(), bld.getSSA() };

   // If it was a MAD, add the carry from the low bits
   // It is not needed if it was a MUL, since we added high(a.low * b.low) to
   // d.high
   if (i->op == OP_MAD)
      bld.mkOp3(OP_MAD, hTy, def[0], op1[0], op2[0], op3[0])->setFlagsDef(1, carry);
   else
      bld.mkOp2(OP_MUL, hTy, def[0], op1[0], op2[0]);

   Instruction *hiPart3 = bld.mkOp3(OP_MAD, hTy, def[1], op1[0], op2[0], tmpRes2Hi);
   hiPart3->subOp = NV50_IR_SUBOP_MUL_HIGH;
   if (i->op == OP_MAD)
      hiPart3->setFlagsSrc(3, carry);

   bld.mkOp2(OP_MERGE, i->dType, i->getDef(0), def[0], def[1]);

   delete_Instruction(fn->getProgram(), i);
}

// =============================================================================

static inline void
updateLdStOffset(Instruction *ldst, int32_t offset, Function *fn)
{
   if (offset != ldst->getSrc(0)->reg.data.offset) {
      if (ldst->getSrc(0)->refCount() > 1)
         ldst->setSrc(0, cloneShallow(fn, ldst->getSrc(0)));
      ldst->getSrc(0)->reg.data.offset = offset;
   }
}

// Combine loads and stores, forward stores to loads where possible.
// uam: low bits known to be zero in the address of an indirect global, shared or local access. A storage buffer's
// address comes from the driver constant buffer's table and is a multiple of 16 (DK_STORAGE_BUF_ALIGNMENT); the
// table of the uniform buffers compute shaders read as storage holds multiples of 256 (DK_UNIFORM_BUF_ALIGNMENT)
static int
driverTableAddressLowZeroBits(const Program *prog, const Value *sym)
{
   if (sym->reg.file != FILE_MEMORY_CONST || sym->reg.fileIndex != prog->driver->io.auxCBSlot)
      return 0;
   // an indirect index into either table is scaled to whole entries (loadResInfo64, loadUboInfo64)
   const int off = sym->reg.data.offset;
   const int buf = prog->driver->io.bufInfoBase;
   const int ubo = prog->driver->io.uboInfoBase;
   const int uboEntry = prog->driver->io.uboInfoEntry;
   if (off >= buf && off < buf + 16 * 16 && !((off - buf) & 15))
      return 4;
   if (prog->getType() == Program::TYPE_COMPUTE && off >= ubo && off < ubo + 16 * uboEntry &&
       !((off - ubo) % uboEntry))
      return 8;
   return 0;
}

static int
knownAddressLowZeroBits(const Program *prog, Value *v, int depth)
{
   if (!v || depth > 8)
      return 0;
   // a table entry read straight as an operand (load propagation)
   if (v->reg.file == FILE_MEMORY_CONST)
      return v->reg.size == 8 ? driverTableAddressLowZeroBits(prog, v) : 0;
   if (v->reg.file == FILE_IMMEDIATE || v->reg.size == 4)
      return knownLowZeroBits(v, 0);
   Instruction *i = v->getUniqueInsn();
   if (!i || i->predSrc >= 0 || i->saturate || i->flagsDef >= 0 || i->flagsSrc >= 0 ||
       typeSizeof(i->dType) != 8)
      return 0;
   for (int s = 0; i->srcExists(s); ++s)
      if (i->src(s).mod)
         return 0;
   switch (i->op) {
   case OP_MOV:
      return i->src(0).getFile() == FILE_GPR ? knownAddressLowZeroBits(prog, i->getSrc(0), depth + 1) : 0;
   case OP_MERGE:
      // the low word decides the alignment
      return i->srcExists(0) && i->getSrc(0)->reg.size == 4 ? knownLowZeroBits(i->getSrc(0), 0) : 0;
   case OP_ADD:
      if (i->subOp || !i->srcExists(1) || i->srcExists(2))
         return 0;
      return MIN2(knownAddressLowZeroBits(prog, i->getSrc(0), depth + 1),
                  knownAddressLowZeroBits(prog, i->getSrc(1), depth + 1));
   case OP_LOAD:
      if (i->src(0).getFile() != FILE_MEMORY_CONST || i->getIndirect(0, 1))
         return 0;
      return driverTableAddressLowZeroBits(prog, i->getSrc(0));
   default:
      return 0;
   }
}

// uam: a wide access of an indirect address must be aligned to its size: in memory only when the address is proven
// to be (UAM_MEM_ASSUME_ALIGNED=1: the old rule, trusted outside compute shaders, refused in them)
static bool
indirectWideAccessAligned(const Program *prog, const Instruction *insn, int size)
{
   const Value *rel = insn->getIndirect(0, 0);
   if (!rel)
      return true;
   const DataFile file = insn->src(0).getFile();
   static const bool assume = getenv("UAM_MEM_ASSUME_ALIGNED") != NULL;
   if (assume || (file != FILE_MEMORY_GLOBAL && file != FILE_MEMORY_SHARED && file != FILE_MEMORY_LOCAL))
      return prog->getType() != Program::TYPE_COMPUTE;
   if (insn->getIndirect(0, 1))
      return false;
   const int need = size > 8 ? 4 : size > 4 ? 3 : 2;
   return knownAddressLowZeroBits(prog, const_cast<Value *>(rel), 0) >= need;
}

class MemoryOpt : public Pass
{
private:
   class Record
   {
   public:
      Record *next;
      Instruction *insn;
      const Value *rel[2];
      const Value *base;
      int32_t offset;
      int8_t fileIndex;
      uint8_t size;
      bool locked;
      Record *prev;

      bool overlaps(const Instruction *ldst) const;

      inline void link(Record **);
      inline void unlink(Record **);
      inline void set(const Instruction *ldst);
   };

public:
   MemoryOpt();

   Record *loads[DATA_FILE_COUNT];
   Record *stores[DATA_FILE_COUNT];

   MemoryPool recordPool;

private:
   virtual bool visit(BasicBlock *);
   bool runOpt(BasicBlock *);

   Record **getList(const Instruction *);

   Record *findRecord(const Instruction *, bool load, bool& isAdjacent) const;

   // merge @insn into load/store instruction from @rec
   bool combineLd(Record *rec, Instruction *ld);
   bool combineSt(Record *rec, Instruction *st);

   bool replaceLdFromLd(Instruction *ld, Record *ldRec);
   bool replaceLdFromSt(Instruction *ld, Record *stRec);
   bool replaceStFromSt(Instruction *restrict st, Record *stRec);

   void addRecord(Instruction *ldst);
   void purgeRecords(Instruction *const st, DataFile);
   void lockStores(Instruction *const ld);
   void reset();

private:
   Record *prevRecord;
};

MemoryOpt::MemoryOpt() : recordPool(sizeof(MemoryOpt::Record), 6)
{
   for (int i = 0; i < DATA_FILE_COUNT; ++i) {
      loads[i] = NULL;
      stores[i] = NULL;
   }
   prevRecord = NULL;
}

void
MemoryOpt::reset()
{
   for (unsigned int i = 0; i < DATA_FILE_COUNT; ++i) {
      Record *it, *next;
      for (it = loads[i]; it; it = next) {
         next = it->next;
         recordPool.release(it);
      }
      loads[i] = NULL;
      for (it = stores[i]; it; it = next) {
         next = it->next;
         recordPool.release(it);
      }
      stores[i] = NULL;
   }
}

bool
MemoryOpt::combineLd(Record *rec, Instruction *ld)
{
   int32_t offRc = rec->offset;
   int32_t offLd = ld->getSrc(0)->reg.data.offset;
   int sizeRc = rec->size;
   int sizeLd = typeSizeof(ld->dType);
   int size = sizeRc + sizeLd;
   int d, j;

   // uam: GM107 indirect constant loads go up to 64 bits (LDC.64) when the address is 8-byte aligned: the low
   // bits of the register must be known to be zero (direct ones are better left as constant operands)
   const bool constPair = ld->getSrc(0)->reg.file == FILE_MEMORY_CONST && size == 8 &&
      prog->getTarget()->getChipset() >= NVISA_GM107_CHIPSET && !rec->rel[1] &&
      (rec->rel[0] && knownLowZeroBits(const_cast<Value *>(rec->rel[0]), 0) >= 3) && !getenv("UAM_NO_CONST_PAIRS");
   if (!constPair && !prog->getTarget()->
       isAccessSupported(ld->getSrc(0)->reg.file, typeOfSize(size)))
      return false;
   // no unaligned loads
   if (((size == 0x8) && (MIN2(offLd, offRc) & 0x7)) ||
       ((size == 0xc) && (MIN2(offLd, offRc) & 0xf)))
      return false;
   // an indirect address must be proven aligned to the new size
   if (!constPair && !indirectWideAccessAligned(prog, ld, size))
      return false;

   assert(sizeRc + sizeLd <= 16 && offRc != offLd);

   // lock any stores that overlap with the load being merged into the
   // existing record.
   lockStores(ld);

   for (j = 0; sizeRc; sizeRc -= rec->insn->getDef(j)->reg.size, ++j);

   if (offLd < offRc) {
      int sz;
      for (sz = 0, d = 0; sz < sizeLd; sz += ld->getDef(d)->reg.size, ++d);
      // d: nr of definitions in ld
      // j: nr of definitions in rec->insn, move:
      for (d = d + j - 1; j > 0; --j, --d)
         rec->insn->setDef(d, rec->insn->getDef(j - 1));

      if (rec->insn->getSrc(0)->refCount() > 1)
         rec->insn->setSrc(0, cloneShallow(func, rec->insn->getSrc(0)));
      rec->offset = rec->insn->getSrc(0)->reg.data.offset = offLd;

      d = 0;
   } else {
      d = j;
   }
   // move definitions of @ld to @rec->insn
   for (j = 0; sizeLd; ++j, ++d) {
      sizeLd -= ld->getDef(j)->reg.size;
      rec->insn->setDef(d, ld->getDef(j));
   }

   rec->size = size;
   rec->insn->getSrc(0)->reg.size = size;
   rec->insn->setType(typeOfSize(size));

   delete_Instruction(prog, ld);

   return true;
}

bool
MemoryOpt::combineSt(Record *rec, Instruction *st)
{
   int32_t offRc = rec->offset;
   int32_t offSt = st->getSrc(0)->reg.data.offset;
   int sizeRc = rec->size;
   int sizeSt = typeSizeof(st->dType);
   int s = sizeSt / 4;
   int size = sizeRc + sizeSt;
   int j, k;
   Value *src[4]; // no modifiers in ValueRef allowed for st
   Value *extra[3];

   if (!prog->getTarget()->
       isAccessSupported(st->getSrc(0)->reg.file, typeOfSize(size)))
      return false;
   // no unaligned stores
   if (size == 8 && MIN2(offRc, offSt) & 0x7)
      return false;
   // an indirect address must be proven aligned to the new size
   if (!indirectWideAccessAligned(prog, st, size))
      return false;

   // There's really no great place to put this in a generic manner. Seemingly
   // wide stores at 0x60 don't work in GS shaders on SM50+. Don't combine
   // those.
   if (prog->getTarget()->getChipset() >= NVISA_GM107_CHIPSET &&
       prog->getType() == Program::TYPE_GEOMETRY &&
       st->getSrc(0)->reg.file == FILE_SHADER_OUTPUT &&
       rec->rel[0] == NULL &&
       MIN2(offRc, offSt) == 0x60)
      return false;

   // remove any existing load/store records for the store being merged into
   // the existing record.
   purgeRecords(st, DATA_FILE_COUNT);

   st->takeExtraSources(0, extra); // save predicate and indirect address

   if (offRc < offSt) {
      // save values from @st
      for (s = 0; sizeSt; ++s) {
         sizeSt -= st->getSrc(s + 1)->reg.size;
         src[s] = st->getSrc(s + 1);
      }
      // set record's values as low sources of @st
      for (j = 1; sizeRc; ++j) {
         sizeRc -= rec->insn->getSrc(j)->reg.size;
         st->setSrc(j, rec->insn->getSrc(j));
      }
      // set saved values as high sources of @st
      for (k = j, j = 0; j < s; ++j)
         st->setSrc(k++, src[j]);

      updateLdStOffset(st, offRc, func);
   } else {
      for (j = 1; sizeSt; ++j)
         sizeSt -= st->getSrc(j)->reg.size;
      for (s = 1; sizeRc; ++j, ++s) {
         sizeRc -= rec->insn->getSrc(s)->reg.size;
         st->setSrc(j, rec->insn->getSrc(s));
      }
      rec->offset = offSt;
   }
   st->putExtraSources(0, extra); // restore pointer and predicate

   delete_Instruction(prog, rec->insn);
   rec->insn = st;
   rec->size = size;
   rec->insn->getSrc(0)->reg.size = size;
   rec->insn->setType(typeOfSize(size));
   return true;
}

void
MemoryOpt::Record::set(const Instruction *ldst)
{
   const Symbol *mem = ldst->getSrc(0)->asSym();
   fileIndex = mem->reg.fileIndex;
   rel[0] = ldst->getIndirect(0, 0);
   rel[1] = ldst->getIndirect(0, 1);
   offset = mem->reg.data.offset;
   base = mem->getBase();
   size = typeSizeof(ldst->sType);
}

void
MemoryOpt::Record::link(Record **list)
{
   next = *list;
   if (next)
      next->prev = this;
   prev = NULL;
   *list = this;
}

void
MemoryOpt::Record::unlink(Record **list)
{
   if (next)
      next->prev = prev;
   if (prev)
      prev->next = next;
   else
      *list = next;
}

MemoryOpt::Record **
MemoryOpt::getList(const Instruction *insn)
{
   if (insn->op == OP_LOAD || insn->op == OP_VFETCH)
      return &loads[insn->src(0).getFile()];
   return &stores[insn->src(0).getFile()];
}

void
MemoryOpt::addRecord(Instruction *i)
{
   Record **list = getList(i);
   Record *it = reinterpret_cast<Record *>(recordPool.allocate());

   it->link(list);
   it->set(i);
   it->insn = i;
   it->locked = false;
}

MemoryOpt::Record *
MemoryOpt::findRecord(const Instruction *insn, bool load, bool& isAdj) const
{
   const Symbol *sym = insn->getSrc(0)->asSym();
   const int size = typeSizeof(insn->sType);
   Record *rec = NULL;
   Record *it = load ? loads[sym->reg.file] : stores[sym->reg.file];

   for (; it; it = it->next) {
      if (it->locked && insn->op != OP_LOAD && insn->op != OP_VFETCH)
         continue;
      if ((it->offset >> 4) != (sym->reg.data.offset >> 4) ||
          it->rel[0] != insn->getIndirect(0, 0) ||
          it->fileIndex != sym->reg.fileIndex ||
          it->rel[1] != insn->getIndirect(0, 1))
         continue;

      if (it->offset < sym->reg.data.offset) {
         if (it->offset + it->size >= sym->reg.data.offset) {
            isAdj = (it->offset + it->size == sym->reg.data.offset);
            if (!isAdj)
               return it;
            if (!(it->offset & 0x7))
               rec = it;
         }
      } else {
         isAdj = it->offset != sym->reg.data.offset;
         if (size <= it->size && !isAdj)
            return it;
         else
         if (!(sym->reg.data.offset & 0x7))
            if (it->offset - size <= sym->reg.data.offset)
               rec = it;
      }
   }
   return rec;
}

bool
MemoryOpt::replaceLdFromSt(Instruction *ld, Record *rec)
{
   Instruction *st = rec->insn;
   int32_t offSt = rec->offset;
   int32_t offLd = ld->getSrc(0)->reg.data.offset;
   int d, s;

   for (s = 1; offSt != offLd && st->srcExists(s); ++s)
      offSt += st->getSrc(s)->reg.size;
   if (offSt != offLd)
      return false;

   for (d = 0; ld->defExists(d) && st->srcExists(s); ++d, ++s) {
      if (ld->getDef(d)->reg.size != st->getSrc(s)->reg.size)
         return false;
      if (st->getSrc(s)->reg.file != FILE_GPR)
         return false;
      ld->def(d).replace(st->src(s), false);
   }
   ld->bb->remove(ld);
   return true;
}

bool
MemoryOpt::replaceLdFromLd(Instruction *ldE, Record *rec)
{
   Instruction *ldR = rec->insn;
   int32_t offR = rec->offset;
   int32_t offE = ldE->getSrc(0)->reg.data.offset;
   int dR, dE;

   assert(offR <= offE);
   for (dR = 0; offR < offE && ldR->defExists(dR); ++dR)
      offR += ldR->getDef(dR)->reg.size;
   if (offR != offE)
      return false;

   for (dE = 0; ldE->defExists(dE) && ldR->defExists(dR); ++dE, ++dR) {
      if (ldE->getDef(dE)->reg.size != ldR->getDef(dR)->reg.size)
         return false;
      ldE->def(dE).replace(ldR->getDef(dR), false);
   }

   delete_Instruction(prog, ldE);
   return true;
}

bool
MemoryOpt::replaceStFromSt(Instruction *restrict st, Record *rec)
{
   const Instruction *const ri = rec->insn;
   Value *extra[3];

   int32_t offS = st->getSrc(0)->reg.data.offset;
   int32_t offR = rec->offset;
   int32_t endS = offS + typeSizeof(st->dType);
   int32_t endR = offR + typeSizeof(ri->dType);

   rec->size = MAX2(endS, endR) - MIN2(offS, offR);

   st->takeExtraSources(0, extra);

   if (offR < offS) {
      Value *vals[10];
      int s, n;
      int k = 0;
      // get non-replaced sources of ri
      for (s = 1; offR < offS; offR += ri->getSrc(s)->reg.size, ++s)
         vals[k++] = ri->getSrc(s);
      n = s;
      // get replaced sources of st
      for (s = 1; st->srcExists(s); offS += st->getSrc(s)->reg.size, ++s)
         vals[k++] = st->getSrc(s);
      // skip replaced sources of ri
      for (s = n; offR < endS; offR += ri->getSrc(s)->reg.size, ++s);
      // get non-replaced sources after values covered by st
      for (; offR < endR; offR += ri->getSrc(s)->reg.size, ++s)
         vals[k++] = ri->getSrc(s);
      assert((unsigned int)k <= ARRAY_SIZE(vals));
      for (s = 0; s < k; ++s)
         st->setSrc(s + 1, vals[s]);
      st->setSrc(0, ri->getSrc(0));
   } else
   if (endR > endS) {
      int j, s;
      for (j = 1; offR < endS; offR += ri->getSrc(j++)->reg.size);
      for (s = 1; offS < endS; offS += st->getSrc(s++)->reg.size);
      for (; offR < endR; offR += ri->getSrc(j++)->reg.size)
         st->setSrc(s++, ri->getSrc(j));
   }
   st->putExtraSources(0, extra);

   delete_Instruction(prog, rec->insn);

   rec->insn = st;
   rec->offset = st->getSrc(0)->reg.data.offset;

   st->setType(typeOfSize(rec->size));

   return true;
}

bool
MemoryOpt::Record::overlaps(const Instruction *ldst) const
{
   Record that;
   that.set(ldst);

   // This assumes that images/buffers can't overlap. They can.
   // TODO: Plumb the restrict logic through, and only skip when it's a
   // restrict situation, or there can implicitly be no writes.
   if (this->fileIndex != that.fileIndex && this->rel[1] == that.rel[1])
      return false;

   if (this->rel[0] || that.rel[0])
      return this->base == that.base;

   return
      (this->offset < that.offset + that.size) &&
      (this->offset + this->size > that.offset);
}

// We must not eliminate stores that affect the result of @ld if
// we find later stores to the same location, and we may no longer
// merge them with later stores.
// The stored value can, however, still be used to determine the value
// returned by future loads.
void
MemoryOpt::lockStores(Instruction *const ld)
{
   for (Record *r = stores[ld->src(0).getFile()]; r; r = r->next)
      if (!r->locked && r->overlaps(ld))
         r->locked = true;
}

// Prior loads from the location of @st are no longer valid.
// Stores to the location of @st may no longer be used to derive
// the value at it nor be coalesced into later stores.
void
MemoryOpt::purgeRecords(Instruction *const st, DataFile f)
{
   if (st)
      f = st->src(0).getFile();

   for (Record *r = loads[f]; r; r = r->next)
      if (!st || r->overlaps(st))
         r->unlink(&loads[f]);

   for (Record *r = stores[f]; r; r = r->next)
      if (!st || r->overlaps(st))
         r->unlink(&stores[f]);
}

bool
MemoryOpt::visit(BasicBlock *bb)
{
   bool ret = runOpt(bb);
   // Run again, one pass won't combine 4 32 bit ld/st to a single 128 bit ld/st
   // where 96 bit memory operations are forbidden.
   if (ret)
      ret = runOpt(bb);
   return ret;
}

bool
MemoryOpt::runOpt(BasicBlock *bb)
{
   Instruction *ldst, *next;
   Record *rec;
   bool isAdjacent = true;

   for (ldst = bb->getEntry(); ldst; ldst = next) {
      bool keep = true;
      bool isLoad = true;
      next = ldst->next;

      if (ldst->op == OP_LOAD || ldst->op == OP_VFETCH) {
         if (ldst->isDead()) {
            // might have been produced by earlier optimization
            delete_Instruction(prog, ldst);
            continue;
         }
      } else
      if (ldst->op == OP_STORE || ldst->op == OP_EXPORT) {
         if (typeSizeof(ldst->dType) == 4 &&
             ldst->src(1).getFile() == FILE_GPR &&
             ldst->getSrc(1)->getInsn()->op == OP_NOP) {
            delete_Instruction(prog, ldst);
            continue;
         }
         isLoad = false;
      } else {
         // TODO: maybe have all fixed ops act as barrier ?
         if (ldst->op == OP_CALL ||
             ldst->op == OP_BAR ||
             ldst->op == OP_MEMBAR) {
            purgeRecords(NULL, FILE_MEMORY_LOCAL);
            purgeRecords(NULL, FILE_MEMORY_GLOBAL);
            purgeRecords(NULL, FILE_MEMORY_SHARED);
            purgeRecords(NULL, FILE_SHADER_OUTPUT);
         } else
         if (ldst->op == OP_ATOM || ldst->op == OP_CCTL) {
            if (ldst->src(0).getFile() == FILE_MEMORY_GLOBAL) {
               purgeRecords(NULL, FILE_MEMORY_LOCAL);
               purgeRecords(NULL, FILE_MEMORY_GLOBAL);
               purgeRecords(NULL, FILE_MEMORY_SHARED);
            } else {
               purgeRecords(NULL, ldst->src(0).getFile());
            }
         } else
         if (ldst->op == OP_EMIT || ldst->op == OP_RESTART) {
            purgeRecords(NULL, FILE_SHADER_OUTPUT);
         }
         continue;
      }
      if (ldst->getPredicate()) // TODO: handle predicated ld/st
         continue;
      if (ldst->perPatch) // TODO: create separate per-patch lists
         continue;

      if (isLoad) {
         DataFile file = ldst->src(0).getFile();

         // if ld l[]/g[] look for previous store to eliminate the reload
         if (file == FILE_MEMORY_GLOBAL || file == FILE_MEMORY_LOCAL) {
            // TODO: shared memory ?
            rec = findRecord(ldst, false, isAdjacent);
            if (rec && !isAdjacent)
               keep = !replaceLdFromSt(ldst, rec);
         }

         // or look for ld from the same location and replace this one
         rec = keep ? findRecord(ldst, true, isAdjacent) : NULL;
         if (rec) {
            if (!isAdjacent)
               keep = !replaceLdFromLd(ldst, rec);
            else
               // or combine a previous load with this one
               keep = !combineLd(rec, ldst);
         }
         if (keep)
            lockStores(ldst);
      } else {
         rec = findRecord(ldst, false, isAdjacent);
         if (rec) {
            if (!isAdjacent)
               keep = !replaceStFromSt(ldst, rec);
            else
               keep = !combineSt(rec, ldst);
         }
         if (keep)
            purgeRecords(ldst, DATA_FILE_COUNT);
      }
      if (keep)
         addRecord(ldst);
   }
   reset();

   return true;
}

// =============================================================================

// Turn control flow into predicated instructions (after register allocation !).
// TODO:
// Could move this to before register allocation on NVC0 and also handle nested
// constructs.
class FlatteningPass : public Pass
{
private:
   virtual bool visit(Function *);
   virtual bool visit(BasicBlock *);

   bool tryPredicateConditional(BasicBlock *);
   void predicateInstructions(BasicBlock *, Value *pred, CondCode cc);
   void tryPropagateBranch(BasicBlock *);
   inline bool isConstantCondition(Value *pred);
   inline bool mayPredicate(const Instruction *, const Value *pred) const;
   inline void removeFlow(Instruction *);

   uint8_t gpr_unit;
};

bool
FlatteningPass::isConstantCondition(Value *pred)
{
   Instruction *insn = pred->getUniqueInsn();
   assert(insn);
   if (insn->op != OP_SET || insn->srcExists(2))
      return false;

   for (int s = 0; s < 2 && insn->srcExists(s); ++s) {
      Instruction *ld = insn->getSrc(s)->getUniqueInsn();
      DataFile file;
      if (ld) {
         if (ld->op != OP_MOV && ld->op != OP_LOAD)
            return false;
         if (ld->src(0).isIndirect(0))
            return false;
         file = ld->src(0).getFile();
      } else {
         file = insn->src(s).getFile();
         // catch $r63 on NVC0 and $r63/$r127 on NV50. Unfortunately maxGPR is
         // in register "units", which can vary between targets.
         if (file == FILE_GPR) {
            Value *v = insn->getSrc(s);
            int bytes = v->reg.data.id * MIN2(v->reg.size, 4);
            int units = bytes >> gpr_unit;
            if (units > prog->maxGPR)
               file = FILE_IMMEDIATE;
         }
      }
      if (file != FILE_IMMEDIATE && file != FILE_MEMORY_CONST)
         return false;
   }
   return true;
}

void
FlatteningPass::removeFlow(Instruction *insn)
{
   FlowInstruction *term = insn ? insn->asFlow() : NULL;
   if (!term)
      return;
   Graph::Edge::Type ty = term->bb->cfg.outgoing().getType();

   if (term->op == OP_BRA) {
      // TODO: this might get more difficult when we get arbitrary BRAs
      if (ty == Graph::Edge::CROSS || ty == Graph::Edge::BACK)
         return;
   } else
   if (term->op != OP_JOIN)
      return;

   Value *pred = term->getPredicate();

   delete_Instruction(prog, term);

   if (pred && pred->refCount() == 0) {
      Instruction *pSet = pred->getUniqueInsn();
      pred->join->reg.data.id = -1; // deallocate
      if (pSet->isDead())
         delete_Instruction(prog, pSet);
   }
}

void
FlatteningPass::predicateInstructions(BasicBlock *bb, Value *pred, CondCode cc)
{
   for (Instruction *i = bb->getEntry(); i; i = i->next) {
      if (i->isNop())
         continue;
      assert(!i->getPredicate());
      i->setPredicate(cc, pred);
   }
   removeFlow(bb->getExit());
}

bool
FlatteningPass::mayPredicate(const Instruction *insn, const Value *pred) const
{
   if (insn->isPseudo())
      return true;
   // TODO: calls where we don't know which registers are modified

   if (!prog->getTarget()->mayPredicate(insn, pred))
      return false;
   for (int d = 0; insn->defExists(d); ++d)
      if (insn->getDef(d)->equals(pred))
         return false;
   return true;
}

// If we jump to BRA/RET/EXIT, replace the jump with it.
// NOTE: We do not update the CFG anymore here !
//
// TODO: Handle cases where we skip over a branch (maybe do that elsewhere ?):
//  BB:0
//   @p0 bra BB:2 -> @!p0 bra BB:3 iff (!) BB:2 immediately adjoins BB:1
//  BB1:
//   bra BB:3
//  BB2:
//   ...
//  BB3:
//   ...
void
FlatteningPass::tryPropagateBranch(BasicBlock *bb)
{
   for (Instruction *i = bb->getExit(); i && i->op == OP_BRA; i = i->prev) {
      BasicBlock *bf = i->asFlow()->target.bb;

      if (bf->getInsnCount() != 1)
         continue;

      FlowInstruction *bra = i->asFlow();
      FlowInstruction *rep = bf->getExit()->asFlow();

      if (!rep || rep->getPredicate())
         continue;
      if (rep->op != OP_BRA &&
          rep->op != OP_JOIN &&
          rep->op != OP_EXIT)
         continue;

      // TODO: If there are multiple branches to @rep, only the first would
      // be replaced, so only remove them after this pass is done ?
      // Also, need to check all incident blocks for fall-through exits and
      // add the branch there.
      bra->op = rep->op;
      bra->target.bb = rep->target.bb;
      if (bf->cfg.incidentCount() == 1)
         bf->remove(rep);
   }
}

bool
FlatteningPass::visit(Function *fn)
{
   gpr_unit = prog->getTarget()->getFileUnit(FILE_GPR);

   return true;
}

bool
FlatteningPass::visit(BasicBlock *bb)
{
   if (tryPredicateConditional(bb))
      return true;

   // try to attach join to previous instruction
   if (prog->getTarget()->hasJoin) {
      Instruction *insn = bb->getExit();
      if (insn && insn->op == OP_JOIN && !insn->getPredicate()) {
         insn = insn->prev;
         if (insn && !insn->getPredicate() &&
             !insn->asFlow() &&
             insn->op != OP_DISCARD &&
             insn->op != OP_TEXBAR &&
             !isTextureOp(insn->op) && // probably just nve4
             !isSurfaceOp(insn->op) && // not confirmed
             insn->op != OP_LINTERP && // probably just nve4
             insn->op != OP_PINTERP && // probably just nve4
             ((insn->op != OP_LOAD && insn->op != OP_STORE && insn->op != OP_ATOM) ||
              (typeSizeof(insn->dType) <= 4 && !insn->src(0).isIndirect(0))) &&
             !insn->isNop()) {
            insn->join = 1;
            bb->remove(bb->getExit());
            return true;
         }
      }
   }

   tryPropagateBranch(bb);

   return true;
}

bool
FlatteningPass::tryPredicateConditional(BasicBlock *bb)
{
   BasicBlock *bL = NULL, *bR = NULL;
   unsigned int nL = 0, nR = 0, limit = 12;
   Instruction *insn;
   unsigned int mask;

   mask = bb->initiatesSimpleConditional();
   if (!mask)
      return false;

   assert(bb->getExit());
   Value *pred = bb->getExit()->getPredicate();
   assert(pred);

   if (isConstantCondition(pred))
      limit = 4;

   Graph::EdgeIterator ei = bb->cfg.outgoing();

   if (mask & 1) {
      bL = BasicBlock::get(ei.getNode());
      for (insn = bL->getEntry(); insn; insn = insn->next, ++nL)
         if (!mayPredicate(insn, pred))
            return false;
      if (nL > limit)
         return false; // too long, do a real branch
   }
   ei.next();

   if (mask & 2) {
      bR = BasicBlock::get(ei.getNode());
      for (insn = bR->getEntry(); insn; insn = insn->next, ++nR)
         if (!mayPredicate(insn, pred))
            return false;
      if (nR > limit)
         return false; // too long, do a real branch
   }

   if (bL)
      predicateInstructions(bL, pred, bb->getExit()->cc);
   if (bR)
      predicateInstructions(bR, pred, inverseCondCode(bb->getExit()->cc));

   if (bb->joinAt) {
      bb->remove(bb->joinAt);
      bb->joinAt = NULL;
   }
   removeFlow(bb->getExit()); // delete the branch/join at the fork point

   // remove potential join operations at the end of the conditional
   if (prog->getTarget()->joinAnterior) {
      bb = BasicBlock::get((bL ? bL : bR)->cfg.outgoing().getNode());
      if (bb->getEntry() && bb->getEntry()->op == OP_JOIN)
         removeFlow(bb->getEntry());
   }

   return true;
}

// =============================================================================

// Fold Immediate into MAD; must be done after register allocation due to
// constraint SDST == SSRC2
// TODO:
// Does NVC0+ have other situations where this pass makes sense?
class PostRaLoadPropagation : public Pass
{
private:
   virtual bool visit(Instruction *);

   void handleMADforNV50(Instruction *);
   void handleMADforNVC0(Instruction *);
};

static bool
post_ra_dead(Instruction *i)
{
   for (int d = 0; i->defExists(d); ++d)
      if (i->getDef(d)->refCount())
         return false;
   return true;
}

// Fold Immediate into MAD; must be done after register allocation due to
// constraint SDST == SSRC2
void
PostRaLoadPropagation::handleMADforNV50(Instruction *i)
{
   if (i->def(0).getFile() != FILE_GPR ||
       i->src(0).getFile() != FILE_GPR ||
       i->src(1).getFile() != FILE_GPR ||
       i->src(2).getFile() != FILE_GPR ||
       i->getDef(0)->reg.data.id != i->getSrc(2)->reg.data.id)
      return;

   if (i->getDef(0)->reg.data.id >= 64 ||
       i->getSrc(0)->reg.data.id >= 64)
      return;

   if (i->flagsSrc >= 0 && i->getSrc(i->flagsSrc)->reg.data.id != 0)
      return;

   if (i->getPredicate())
      return;

   Value *vtmp;
   Instruction *def = i->getSrc(1)->getInsn();

   if (def && def->op == OP_SPLIT && typeSizeof(def->sType) == 4)
      def = def->getSrc(0)->getInsn();
   if (def && def->op == OP_MOV && def->src(0).getFile() == FILE_IMMEDIATE) {
      vtmp = i->getSrc(1);
      if (isFloatType(i->sType)) {
         i->setSrc(1, def->getSrc(0));
      } else {
         ImmediateValue val;
         // getImmediate() has side-effects on the argument so this *shouldn't*
         // be folded into the assert()
         MAYBE_UNUSED bool ret = def->src(0).getImmediate(val);
         assert(ret);
         if (i->getSrc(1)->reg.data.id & 1)
            val.reg.data.u32 >>= 16;
         val.reg.data.u32 &= 0xffff;
         i->setSrc(1, new_ImmediateValue(prog, val.reg.data.u32));
      }

      /* There's no post-RA dead code elimination, so do it here
       * XXX: if we add more code-removing post-RA passes, we might
       *      want to create a post-RA dead-code elim pass */
      if (post_ra_dead(vtmp->getInsn())) {
         Value *src = vtmp->getInsn()->getSrc(0);
         // Careful -- splits will have already been removed from the
         // functions. Don't double-delete.
         if (vtmp->getInsn()->bb)
            delete_Instruction(prog, vtmp->getInsn());
         if (src->getInsn() && post_ra_dead(src->getInsn()))
            delete_Instruction(prog, src->getInsn());
      }
   }
}

void
PostRaLoadPropagation::handleMADforNVC0(Instruction *i)
{
   if (i->def(0).getFile() != FILE_GPR ||
       i->src(0).getFile() != FILE_GPR ||
       i->src(1).getFile() != FILE_GPR ||
       i->src(2).getFile() != FILE_GPR ||
       i->getDef(0)->reg.data.id != i->getSrc(2)->reg.data.id)
      return;

   // TODO: gm107 can also do this for S32, maybe other chipsets as well
   if (i->dType != TYPE_F32)
      return;

   if ((i->src(2).mod | Modifier(NV50_IR_MOD_NEG)) != Modifier(NV50_IR_MOD_NEG))
      return;

   ImmediateValue val;
   int s;

   if (i->src(0).getImmediate(val))
      s = 1;
   else if (i->src(1).getImmediate(val))
      s = 0;
   else
      return;

   if ((i->src(s).mod | Modifier(NV50_IR_MOD_NEG)) != Modifier(NV50_IR_MOD_NEG))
      return;

   if (s == 1)
      i->swapSources(0, 1);

   Instruction *imm = i->getSrc(1)->getInsn();
   i->setSrc(1, imm->getSrc(0));
   if (post_ra_dead(imm))
      delete_Instruction(prog, imm);
}

bool
PostRaLoadPropagation::visit(Instruction *i)
{
   switch (i->op) {
   case OP_FMA:
   case OP_MAD:
      if (prog->getTarget()->getChipset() < 0xc0)
         handleMADforNV50(i);
      else
         handleMADforNVC0(i);
      break;
   default:
      break;
   }

   return true;
}

// =============================================================================

// uam: after register allocation, drops a 32-bit MOV whose destination already holds the same register's value or the
// same immediate, from an earlier MOV of the block not clobbered since. Texture instructions read their coordinates
// from consecutive registers, so the allocator copies each coordinate into place; consecutive fetches that share
// coordinates then copied them again.
class PostRaCopyElim : public Pass
{
private:
   virtual bool visit(BasicBlock *);

   std::map<int32_t, uint64_t> holds; // GPR -> the GPR or (1 << 32 | immediate) it is a copy of
   void forget(int32_t reg);
};

void
PostRaCopyElim::forget(int32_t reg)
{
   holds.erase(reg);
   for (std::map<int32_t, uint64_t>::iterator it = holds.begin(); it != holds.end();) {
      if (it->second == (uint64_t)(uint32_t)reg)
         holds.erase(it++);
      else
         ++it;
   }
}

static bool
post_ra_copy_key(const Instruction *i, int32_t *dst, uint64_t *key)
{
   if (i->op != OP_MOV || i->predSrc >= 0 || i->defExists(1) || !i->srcExists(0) || i->src(0).mod ||
       i->src(0).isIndirect(0) || i->getDef(0)->reg.file != FILE_GPR || i->getDef(0)->reg.size != 4 ||
       typeSizeof(i->dType) != 4)
      return false;
   const Value *s = i->getSrc(0);
   if (s->reg.file == FILE_GPR && s->reg.size == 4)
      *key = (uint32_t)s->reg.data.id;
   else if (s->reg.file == FILE_IMMEDIATE)
      *key = (UINT64_C(1) << 32) | s->reg.data.u32;
   else
      return false;
   *dst = i->getDef(0)->reg.data.id;
   return true;
}

bool
PostRaCopyElim::visit(BasicBlock *bb)
{
   holds.clear();
   Instruction *next;
   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;
      int32_t dst;
      uint64_t key;
      if (post_ra_copy_key(i, &dst, &key)) {
         std::map<int32_t, uint64_t>::iterator it = holds.find(dst);
         if (key == (uint64_t)(uint32_t)dst || (it != holds.end() && it->second == key)) {
            delete_Instruction(prog, i);
            continue;
         }
         forget(dst);
         holds[dst] = key;
         continue;
      }
      if (i->op == OP_CALL || i->asFlow()) {
         holds.clear();
         continue;
      }
      for (int d = 0; i->defExists(d); ++d) {
         const Value *v = i->getDef(d);
         if (v->reg.file != FILE_GPR)
            continue;
         for (int k = 0; k < (v->reg.size + 3) / 4; ++k)
            forget(v->reg.data.id + k);
      }
   }
   return true;
}

// =============================================================================

// Common subexpression elimination. Stupid O^2 implementation.
class LocalCSE : public Pass
{
private:
   virtual bool visit(BasicBlock *);

   inline bool tryReplace(Instruction **, Instruction *);

   DLList ops[OP_LAST + 1];
};

// uam: the translator interpolates a fragment input where each instruction reads it, and CSE only merges copies
// within a block, so an input read in several blocks was interpolated again in each. An interpolation that occurs
// more than once (same input, mode and w, no indirect address, not predicated) is done once in the entry block and
// every copy uses that value.
class MergeInterpolations : public Pass
{
private:
   virtual bool visit(Function *);
};

static bool
sameInterpolation(const Instruction *a, const Instruction *b)
{
   if (a->op != b->op || a->ipa != b->ipa || a->dType != b->dType || a->subOp != b->subOp)
      return false;
   const Symbol *sa = a->getSrc(0)->asSym(), *sb = b->getSrc(0)->asSym();
   if (!sa || !sb || sa->reg.file != sb->reg.file || sa->reg.data.offset != sb->reg.data.offset ||
       sa->reg.fileIndex != sb->reg.fileIndex)
      return false;
   return a->op != OP_PINTERP || a->getSrc(1) == b->getSrc(1);
}

static bool
mergeableInterpolation(const Instruction *i)
{
   if ((i->op != OP_LINTERP && i->op != OP_PINTERP) || i->predSrc >= 0 || i->src(0).isIndirect(0) ||
       !i->getSrc(0)->asSym() || i->defExists(1))
      return false;
   // an offset or sample source (interpolateAtOffset/AtSample) is not compared: leave those alone
   if (i->op == OP_LINTERP && i->srcExists(1))
      return false;
   if (i->op == OP_PINTERP) {
      if (!i->srcExists(1) || i->srcExists(2))
         return false;
      // w must be available at the end of the entry block
      const Instruction *w = i->getSrc(1)->getUniqueInsn();
      if (!w || w->bb != BasicBlock::get(i->bb->getFunction()->cfg.getRoot()))
         return false;
   }
   return true;
}

bool
MergeInterpolations::visit(Function *fn)
{
   if (prog->getType() != Program::TYPE_FRAGMENT)
      return true;
   BasicBlock *entry = BasicBlock::get(fn->cfg.getRoot());
   std::vector<Instruction *> all;
   for (IteratorRef it = fn->cfg.iteratorDFS(false); !it->end(); it->next()) {
      BasicBlock *bb = BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get()));
      for (Instruction *i = bb->getEntry(); i; i = i->next)
         if (mergeableInterpolation(i))
            all.push_back(i);
   }
   std::vector<bool> gone(all.size(), false);
   for (size_t a = 0; a < all.size(); ++a) {
      if (gone[a])
         continue;
      std::vector<size_t> same;
      for (size_t b = a + 1; b < all.size(); ++b)
         if (!gone[b] && sameInterpolation(all[a], all[b]))
            same.push_back(b);
      if (same.empty())
         continue;
      // keep a copy where it already precedes every other copy and its uses, so nothing else moves: the first one in
      // the block when all are in one block, else the first one in the entry block; with none there, the first copy
      // moves to the end of the entry block (before its branch), which dominates the others
      same.push_back(a);
      BasicBlock *home = all[a]->bb;
      bool oneBlock = true, inEntry = false;
      for (size_t k = 0; k < same.size(); ++k) {
         oneBlock &= all[same[k]]->bb == home;
         inEntry |= all[same[k]]->bb == entry;
      }
      BasicBlock *from = oneBlock ? home : inEntry ? entry : NULL;
      Instruction *keep = NULL;
      if (from) {
         for (Instruction *i = from->getEntry(); i && !keep; i = i->next)
            for (size_t k = 0; k < same.size(); ++k)
               if (all[same[k]] == i)
                  keep = i;
      } else {
         keep = all[a];
         keep->bb->remove(keep);
         Instruction *exit = entry->getExit();
         if (exit && exit->asFlow())
            entry->insertBefore(exit, keep);
         else
            entry->insertTail(keep);
      }
      for (size_t k = 0; k < same.size(); ++k) {
         Instruction *dup = all[same[k]];
         gone[same[k]] = true;
         if (dup == keep)
            continue;
         dup->def(0).replace(keep->getDef(0), false);
         delete_Instruction(prog, dup);
      }
   }
   return true;
}

class GlobalCSE : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

bool
Instruction::isActionEqual(const Instruction *that) const
{
   if (this->op != that->op ||
       this->dType != that->dType ||
       this->sType != that->sType)
      return false;
   if (this->cc != that->cc)
      return false;

   if (this->asTex()) {
      if (memcmp(&this->asTex()->tex,
                 &that->asTex()->tex,
                 sizeof(this->asTex()->tex)))
         return false;
   } else
   if (this->asCmp()) {
      if (this->asCmp()->setCond != that->asCmp()->setCond)
         return false;
   } else
   if (this->asFlow()) {
      return false;
   } else
   if (this->op == OP_PHI && this->bb != that->bb) {
      /* TODO: we could probably be a bit smarter here by following the
       * control flow, but honestly, it is quite painful to check */
      return false;
   } else {
      if (this->ipa != that->ipa ||
          this->lanes != that->lanes ||
          this->perPatch != that->perPatch)
         return false;
      if (this->postFactor != that->postFactor)
         return false;
   }

   if (this->subOp != that->subOp ||
       this->saturate != that->saturate ||
       this->rnd != that->rnd ||
       this->ftz != that->ftz ||
       this->dnz != that->dnz ||
       this->cache != that->cache ||
       this->mask != that->mask)
      return false;

   return true;
}

bool
Instruction::isResultEqual(const Instruction *that) const
{
   unsigned int d, s;

   // NOTE: location of discard only affects tex with liveOnly and quadops
   if (!this->defExists(0) && this->op != OP_DISCARD)
      return false;

   if (!isActionEqual(that))
      return false;

   if (this->predSrc != that->predSrc)
      return false;

   for (d = 0; this->defExists(d); ++d) {
      if (!that->defExists(d) ||
          !this->getDef(d)->equals(that->getDef(d), false))
         return false;
   }
   if (that->defExists(d))
      return false;

   for (s = 0; this->srcExists(s); ++s) {
      if (!that->srcExists(s))
         return false;
      if (this->src(s).mod != that->src(s).mod)
         return false;
      if (!this->getSrc(s)->equals(that->getSrc(s), true))
         return false;
   }
   if (that->srcExists(s))
      return false;

   if (op == OP_LOAD || op == OP_VFETCH || op == OP_ATOM) {
      switch (src(0).getFile()) {
      case FILE_MEMORY_CONST:
      case FILE_SHADER_INPUT:
         return true;
      case FILE_SHADER_OUTPUT:
         return bb->getProgram()->getType() == Program::TYPE_TESSELLATION_EVAL;
      default:
         return false;
      }
   }

   return true;
}

// pull through common expressions from different in-blocks
bool
GlobalCSE::visit(BasicBlock *bb)
{
   Instruction *phi, *next, *ik;
   int s;

   // TODO: maybe do this with OP_UNION, too

   for (phi = bb->getPhi(); phi && phi->op == OP_PHI; phi = next) {
      next = phi->next;
      if (phi->getSrc(0)->refCount() > 1)
         continue;
      ik = phi->getSrc(0)->getInsn();
      if (!ik)
         continue; // probably a function input
      if (ik->defCount(0xff) > 1)
         continue; // too painful to check if we can really push this forward
      for (s = 1; phi->srcExists(s); ++s) {
         if (phi->getSrc(s)->refCount() > 1)
            break;
         if (!phi->getSrc(s)->getInsn() ||
             !phi->getSrc(s)->getInsn()->isResultEqual(ik))
            break;
      }
      if (!phi->srcExists(s)) {
         assert(ik->op != OP_PHI);
         Instruction *entry = bb->getEntry();
         ik->bb->remove(ik);
         if (!entry || entry->op != OP_JOIN)
            bb->insertHead(ik);
         else
            bb->insertAfter(entry, ik);
         ik->setDef(0, phi->getDef(0));
         delete_Instruction(prog, phi);
      }
   }

   return true;
}

bool
LocalCSE::tryReplace(Instruction **ptr, Instruction *i)
{
   Instruction *old = *ptr;

   // TODO: maybe relax this later (causes trouble with OP_UNION)
   if (i->isPredicated())
      return false;

   if (!old->isResultEqual(i))
      return false;

   for (int d = 0; old->defExists(d); ++d)
      old->def(d).replace(i->getDef(d), false);
   delete_Instruction(prog, old);
   *ptr = NULL;
   return true;
}

bool
LocalCSE::visit(BasicBlock *bb)
{
   unsigned int replaced;

   do {
      Instruction *ir, *next;

      replaced = 0;

      // will need to know the order of instructions
      int serial = 0;
      for (ir = bb->getFirst(); ir; ir = ir->next)
         ir->serial = serial++;

      for (ir = bb->getFirst(); ir; ir = next) {
         int s;
         Value *src = NULL;

         next = ir->next;

         if (ir->fixed) {
            ops[ir->op].insert(ir);
            continue;
         }

         for (s = 0; ir->srcExists(s); ++s)
            if (ir->getSrc(s)->asLValue())
               if (!src || ir->getSrc(s)->refCount() < src->refCount())
                  src = ir->getSrc(s);

         if (src) {
            for (Value::UseIterator it = src->uses.begin();
                 it != src->uses.end(); ++it) {
               Instruction *ik = (*it)->getInsn();
               if (ik && ik->bb == ir->bb && ik->serial < ir->serial)
                  if (tryReplace(&ir, ik))
                     break;
            }
         } else {
            DLLIST_FOR_EACH(&ops[ir->op], iter)
            {
               Instruction *ik = reinterpret_cast<Instruction *>(iter.get());
               if (tryReplace(&ir, ik))
                  break;
            }
         }

         if (ir)
            ops[ir->op].insert(ir);
         else
            ++replaced;
      }
      for (unsigned int i = 0; i <= OP_LAST; ++i)
         ops[i].clear();

   } while (replaced);

   return true;
}

// =============================================================================

// Remove computations of unused values.
class DeadCodeElim : public Pass
{
public:
   bool buryAll(Program *);

private:
   virtual bool visit(BasicBlock *);

   void checkSplitLoad(Instruction *ld); // for partially dead loads

   unsigned int deadCount;
};

bool
DeadCodeElim::buryAll(Program *prog)
{
   do {
      deadCount = 0;
      if (!this->run(prog, false, false))
         return false;
   } while (deadCount);

   return true;
}

bool
DeadCodeElim::visit(BasicBlock *bb)
{
   Instruction *prev;

   for (Instruction *i = bb->getExit(); i; i = prev) {
      prev = i->prev;
      if (i->isDead()) {
         ++deadCount;
         delete_Instruction(prog, i);
      } else
      if (i->defExists(1) &&
          i->subOp == 0 &&
          (i->op == OP_VFETCH || i->op == OP_LOAD)) {
         checkSplitLoad(i);
      } else
      if (i->defExists(0) && !i->getDef(0)->refCount()) {
         if (i->op == OP_ATOM ||
             i->op == OP_SUREDP ||
             i->op == OP_SUREDB) {
            i->setDef(0, NULL);
            if (i->op == OP_ATOM && i->subOp == NV50_IR_SUBOP_ATOM_EXCH) {
               i->cache = CACHE_CV;
               i->op = OP_STORE;
               i->subOp = 0;
            }
         } else if (i->op == OP_LOAD && i->subOp == NV50_IR_SUBOP_LOAD_LOCKED) {
            i->setDef(0, i->getDef(1));
            i->setDef(1, NULL);
         }
      }
   }
   return true;
}

// Each load can go into up to 4 destinations, any of which might potentially
// be dead (i.e. a hole). These can always be split into 2 loads, independent
// of where the holes are. We find the first contiguous region, put it into
// the first load, and then put the second contiguous region into the second
// load. There can be at most 2 contiguous regions.
//
// Note that there are some restrictions, for example it's not possible to do
// a 64-bit load that's not 64-bit aligned, so such a load has to be split
// up. Also hardware doesn't support 96-bit loads, so those also have to be
// split into a 64-bit and 32-bit load.
void
DeadCodeElim::checkSplitLoad(Instruction *ld1)
{
   Instruction *ld2 = NULL; // can get at most 2 loads
   Value *def1[4];
   Value *def2[4];
   int32_t addr1, addr2;
   int32_t size1, size2;
   int d, n1, n2;
   uint32_t mask = 0xffffffff;

   for (d = 0; ld1->defExists(d); ++d)
      if (!ld1->getDef(d)->refCount() && ld1->getDef(d)->reg.data.id < 0)
         mask &= ~(1 << d);
   if (mask == 0xffffffff)
      return;

   addr1 = ld1->getSrc(0)->reg.data.offset;
   n1 = n2 = 0;
   size1 = size2 = 0;

   // Compute address/width for first load
   for (d = 0; ld1->defExists(d); ++d) {
      if (mask & (1 << d)) {
         if (size1 && (addr1 & 0x7))
            break;
         def1[n1] = ld1->getDef(d);
         size1 += def1[n1++]->reg.size;
      } else
      if (!n1) {
         addr1 += ld1->getDef(d)->reg.size;
      } else {
         break;
      }
   }

   // Scale back the size of the first load until it can be loaded. This
   // typically happens for TYPE_B96 loads.
   while (n1 &&
          !prog->getTarget()->isAccessSupported(ld1->getSrc(0)->reg.file,
                                                typeOfSize(size1))) {
      size1 -= def1[--n1]->reg.size;
      d--;
   }

   // Compute address/width for second load
   for (addr2 = addr1 + size1; ld1->defExists(d); ++d) {
      if (mask & (1 << d)) {
         assert(!size2 || !(addr2 & 0x7));
         def2[n2] = ld1->getDef(d);
         size2 += def2[n2++]->reg.size;
      } else if (!n2) {
         assert(!n2);
         addr2 += ld1->getDef(d)->reg.size;
      } else {
         break;
      }
   }

   // Make sure that we've processed all the values
   for (; ld1->defExists(d); ++d)
      assert(!(mask & (1 << d)));

   updateLdStOffset(ld1, addr1, func);
   ld1->setType(typeOfSize(size1));
   for (d = 0; d < 4; ++d)
      ld1->setDef(d, (d < n1) ? def1[d] : NULL);

   if (!n2)
      return;

   ld2 = cloneShallow(func, ld1);
   updateLdStOffset(ld2, addr2, func);
   ld2->setType(typeOfSize(size2));
   for (d = 0; d < 4; ++d)
      ld2->setDef(d, (d < n2) ? def2[d] : NULL);

   ld1->bb->insertAfter(ld1, ld2);
}

// =============================================================================

// Tries to improve dual issueing trivially
//
// the PASS checks for every instruction A,B with A->next == B and
// !canDualIssue(A,B), if there is a Instruction C in the same BB which can be
// moved between A and B and canDualIssue(A,C) is true
class PostRADualIssue : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

// How an instruction takes part in memory ordering, for moving instructions past each other: register
// dependencies are checked elsewhere (isCommutationLegal), this is about memory and side effects.
enum MemoryOrderClass
{
   MEMORY_NONE,   // touches no memory
   MEMORY_READ,   // reads memory that the program can also write
   MEMORY_WRITE,  // writes memory
   MEMORY_FENCE,  // orders, kills or synchronises: nothing that touches memory may cross it
};

static MemoryOrderClass
getMemoryOrderClass(const Instruction *insn)
{
   switch (insn->op) {
   case OP_LOAD:
      // constant buffers cannot be written by the program
      if (insn->src(0).getFile() == FILE_MEMORY_CONST)
         return MEMORY_NONE;
      return MEMORY_READ;
   case OP_VFETCH:
   case OP_PFETCH:
   case OP_AFETCH:
   case OP_LINTERP:
   case OP_PINTERP:
   case OP_TEX:
   case OP_TXB:
   case OP_TXL:
   case OP_TXF:
   case OP_TXQ:
   case OP_TXD:
   case OP_TXG:
   case OP_TXLQ:
   case OP_SULDB:
   case OP_SULDP:
   case OP_PIXLD:
      return MEMORY_READ;
   case OP_STORE:
   case OP_EXPORT:
   case OP_ATOM:
   case OP_SUSTB:
   case OP_SUSTP:
   case OP_SUREDB:
   case OP_SUREDP:
      return MEMORY_WRITE;
   case OP_DISCARD:
   case OP_BAR:
   case OP_MEMBAR:
   case OP_EMIT:
   case OP_RESTART:
   case OP_TEXBAR:
   case OP_CCTL:
   case OP_WRSV:
   case OP_RDSV:
   case OP_QUADON:
   case OP_QUADPOP:
   case OP_SHFL:
   case OP_VOTE:
      return MEMORY_FENCE;
   default:
      return insn->fixed ? MEMORY_FENCE : MEMORY_NONE;
   }
}

// The memory a read or write touches, in groups that cannot alias each other: shader inputs, shader outputs,
// shared, local, and the rest (global memory, images and textures may all be the same buffer)
static int
getMemorySpace(const Instruction *insn)
{
   if (insn->asTex() || !insn->srcExists(0))
      return FILE_MEMORY_GLOBAL;
   switch (insn->src(0).getFile()) {
   case FILE_SHADER_INPUT:
   case FILE_SHADER_OUTPUT:
   case FILE_MEMORY_SHARED:
   case FILE_MEMORY_LOCAL:
      return insn->src(0).getFile();
   default:
      return FILE_MEMORY_GLOBAL;
   }
}

// Whether a and b must keep their order for memory and side effects
static bool
isMemoryOrdered(const Instruction *a, const Instruction *b)
{
   MemoryOrderClass ca = getMemoryOrderClass(a), cb = getMemoryOrderClass(b);
   if (ca == MEMORY_NONE || cb == MEMORY_NONE)
      return false;
   // uam: a discard may move up past reads (textures, interpolations, loads), as NVIDIA's compiler moves it to just
   // after its condition (discarded pixels still count as helpers for the derivatives of the others in their quad);
   // a read never moves up past a discard, which would only delay the discard. Writes and fences keep their order.
   // (a comes before b)
   static const bool discardFence = getenv("UAM_DISCARD_FENCE") != NULL;
   if (!discardFence && b->op == OP_DISCARD && ca == MEMORY_READ)
      return false;
   if (ca == MEMORY_FENCE || cb == MEMORY_FENCE)
      return true;
   // two reads may pass each other; a write orders against anything touching the same memory
   if (ca == MEMORY_READ && cb == MEMORY_READ)
      return false;
   if (getMemorySpace(a) != getMemorySpace(b))
      return false;
   // in the same memory, accesses at fixed addresses that do not overlap may pass each other
   if (!a->asTex() && !b->asTex() && a->srcExists(0) && b->srcExists(0) &&
       a->src(0).getFile() == b->src(0).getFile() &&
       !a->src(0).isIndirect(0) && !b->src(0).isIndirect(0) &&
       !a->src(0).isIndirect(1) && !b->src(0).isIndirect(1)) {
      const Symbol *sa = a->getSrc(0)->asSym(), *sb = b->getSrc(0)->asSym();
      if (sa && sb && sa->reg.fileIndex == sb->reg.fileIndex && sa->reg.size && sb->reg.size) {
         int32_t a0 = sa->reg.data.offset, a1 = a0 + sa->reg.size;
         int32_t b0 = sb->reg.data.offset, b1 = b0 + sb->reg.size;
         if (a1 <= b0 || b1 <= a0)
            return false;
      }
   }
   return true;
}

static bool
isChainedCommutationLegal(Instruction *a, Instruction *b)
{
   Instruction *it = b->prev;
   do {
      if (!it->isCommutationLegal(b) || isMemoryOrdered(it, b))
         return false;
      it = it->prev;
   } while (it != a);
   return true;
}

// uam: an if whose condition is the same for every thread of a warp (computed only from immediates and constant
// buffers) cannot make a warp diverge, so it needs no convergence point: its JOINAT (SSY) and JOIN (SYNC) are
// dropped and it stays a plain branch. Uniformity is decided conservatively: phis, fetches, interpolation, system
// values and loads from writable memory are not uniform.
class UniformBranchJoins : public Pass
{
private:
   virtual bool visit(BasicBlock *);
   bool uniform(Value *, int depth);
   std::map<Value *, bool> known;
};

bool
UniformBranchJoins::uniform(Value *v, int depth)
{
   if (!v)
      return true;
   if (v->asImm())
      return true;
   if (Symbol *sym = v->asSym())
      return sym->reg.file == FILE_MEMORY_CONST;
   std::map<Value *, bool>::iterator it = known.find(v);
   if (it != known.end())
      return it->second;
   if (depth > 64)
      return false;
   bool res = false;
   Instruction *insn = v->getUniqueInsn();
   if (insn && !insn->asTex() && !insn->asFlow() && !insn->fixed && insn->op != OP_PHI && insn->op != OP_UNION &&
       insn->predSrc < 0) {
      switch (insn->op) {
      case OP_VFETCH:
      case OP_PFETCH:
      case OP_AFETCH:
      case OP_LINTERP:
      case OP_PINTERP:
      case OP_RDSV:
      case OP_SHFL:
      case OP_VOTE:
      case OP_QUADOP:
      case OP_DFDX:
      case OP_DFDY:
      case OP_ATOM:
      case OP_SULDB:
      case OP_SULDP:
      case OP_PIXLD:
         break;
      case OP_LOAD:
         if (insn->src(0).getFile() != FILE_MEMORY_CONST)
            break;
         /* fallthrough */
      default:
         res = true;
         for (int s = 0; res && insn->srcExists(s); ++s) {
            if (!uniform(insn->getSrc(s), depth + 1))
               res = false;
            for (int k = 0; res && k < 2; ++k)
               if (insn->src(s).isIndirect(k) && !uniform(insn->getIndirect(s, k), depth + 1))
                  res = false;
         }
         break;
      }
   }
   known[v] = res;
   return res;
}

bool
UniformBranchJoins::visit(BasicBlock *bb)
{
   FlowInstruction *bra = bb->getExit() ? bb->getExit()->asFlow() : NULL;
   if (!bb->joinAt || !bra || bra->op != OP_BRA || !bra->getPredicate() || !uniform(bra->getPredicate(), 0))
      return true;
   BasicBlock *conv = bb->joinAt->asFlow()->target.bb;
   if (!conv || !conv->getEntry() || conv->getEntry()->op != OP_JOIN)
      return true;
   delete_Instruction(prog, conv->getEntry());
   delete_Instruction(prog, bb->joinAt);
   bb->joinAt = NULL;
   return true;
}

// whether gm107 tracks the result with a dependency barrier (TargetGM107::isBarrierRequired: variable latency)
static bool
schedUsesBarrier(const Instruction *i)
{
   if (i->dType == TYPE_F64 || i->sType == TYPE_F64)
      return true;
   if (isTextureOp(i->op) || isSurfaceOp(i->op))
      return true;
   switch (i->op) {
   case OP_LOAD: case OP_VFETCH: case OP_PFETCH: case OP_AFETCH: case OP_ATOM: case OP_RDSV:
   case OP_COS: case OP_EX2: case OP_LG2: case OP_LINTERP: case OP_PINTERP: case OP_RCP: case OP_RSQ: case OP_SIN:
   case OP_SQRT: case OP_BFIND: case OP_POPCNT:
      return true;
   default:
      return false;
   }
}

// whether the barrier-tracked result takes long (memory): short ones (interpolation, SFU) release their barrier soon
static bool
schedLongBarrier(const Instruction *i)
{
   return isTextureOp(i->op) || isSurfaceOp(i->op) || i->op == OP_ATOM ||
      ((i->op == OP_LOAD || i->op == OP_VFETCH) && !(i->srcExists(0) && i->src(0).getFile() == FILE_MEMORY_CONST));
}

// whether one more barrier-tracked result may be pending: at most 4 long ones and 6 in all
static bool
schedBarrierRoom(const std::vector<int> &pending, const std::vector<Instruction *> &insns, int i)
{
   int longs = 0;
   for (size_t k = 0; k < pending.size(); ++k)
      longs += schedLongBarrier(insns[pending[k]]);
   if (schedLongBarrier(insns[i]) && longs >= 4)
      return false;
   return pending.size() < 6;
}

// uam: register allocation reuses one predicate register for consecutive conditions (P0 written, used, written
// again...), which chains them: no comparison can be scheduled before the uses of the previous one, and each waits
// for the full predicate latency. Within a block, a predicate value that is fully overwritten later in the same block
// (so it does not live past it) moves to a predicate register the function never uses, with its uses, letting the
// post-RA scheduler overlap the comparisons.
class PostRaPredicateRename : public Pass
{
private:
   virtual bool visit(Function *);
};

static int
predId(const Value *v)
{
   if (!v || v->reg.file != FILE_PREDICATE)
      return -1;
   const int id = v->reg.data.id;
   return id >= 0 && id < 7 ? id : -1;
}

bool
PostRaPredicateRename::visit(Function *fn)
{
   if (getenv("UAM_NO_PRED_RENAME"))
      return true;
   bool used[7] = {};
   // every block of the function, also those a redirected branch reaches without a CFG edge
   for (ArrayList::Iterator bi = fn->allBBlocks.iterator(); !bi.end(); bi.next()) {
      BasicBlock *bb = reinterpret_cast<BasicBlock *>(bi.get());
      for (Instruction *i = bb->getFirst(); i; i = i->next) {
         if (i->op == OP_CALL)
            return true;
         for (int s = 0; i->srcExists(s); ++s) {
            const int id = predId(i->src(s).rep());
            if (id >= 0)
               used[id] = true;
            else if (i->src(s).getFile() == FILE_PREDICATE)
               return true; // unexpected predicate id
         }
         for (int d = 0; i->defExists(d); ++d) {
            const int id = predId(i->def(d).rep());
            if (id >= 0)
               used[id] = true;
            else if (i->def(d).getFile() == FILE_PREDICATE)
               return true;
         }
      }
   }
   std::vector<int> freeIds;
   for (int p = 0; p < 7; ++p)
      if (!used[p])
         freeIds.push_back(p);
   if (freeIds.empty())
      return true;

   struct Range { Instruction *def; int d; int start, end; std::vector<std::pair<Instruction *, int> > uses; bool ok; };
   for (IteratorRef it = fn->cfg.iteratorDFS(); !it->end(); it->next()) {
      BasicBlock *bb = BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get()));
      std::vector<Range> done;
      Range open[7];
      bool isOpen[7] = {};
      int pos = 0;
      for (Instruction *i = bb->getEntry(); i; i = i->next, ++pos) {
         for (int s = 0; i->srcExists(s); ++s) {
            const int id = predId(i->src(s).rep());
            if (id >= 0 && isOpen[id])
               open[id].uses.push_back(std::make_pair(i, s));
         }
         // a branch or any other flow instruction inside the block (blocks merged after flattening) may lead to code
         // that reads the predicate as it is now: nothing open may move
         if (i->asFlow() || i->op == OP_EXIT || i->op == OP_DISCARD || i->join)
            for (int p = 0; p < 7; ++p)
               if (isOpen[p])
                  open[p].ok = false;
         for (int d = 0; i->defExists(d); ++d) {
            const int id = predId(i->def(d).rep());
            if (id < 0)
               continue;
            const bool full = !i->getPredicate();
            if (isOpen[id]) {
               if (full) {
                  open[id].end = pos;
                  if (open[id].ok)
                     done.push_back(open[id]);
               }
            }
            Range r;
            r.def = i;
            r.d = d;
            r.start = pos;
            r.end = -1;
            // a predicated write keeps the old value where it does not execute: neither part can move
            r.ok = full && !i->asFlow() && !i->fixed;
            if (!full && isOpen[id])
               open[id].ok = false;
            open[id] = r;
            isOpen[id] = true;
         }
      }
      // debug: the instruction that defines the predicate each instruction reads, before and after renaming
      std::vector<const Instruction *> reachBefore;
      const bool check = getenv("UAM_VERIFY_PRED_RENAME") != NULL;
      auto reaching = [&](std::vector<const Instruction *> &out) {
         const Instruction *last[7] = {};
         bool seen[7] = {};
         for (Instruction *i = bb->getEntry(); i; i = i->next) {
            for (int s = 0; i->srcExists(s); ++s) {
               const int id = predId(i->src(s).rep());
               if (id >= 0)
                  out.push_back(seen[id] ? last[id] : NULL);
            }
            for (int d = 0; i->defExists(d); ++d) {
               const int id = predId(i->def(d).rep());
               if (id >= 0) {
                  seen[id] = true;
                  last[id] = i;
               }
            }
         }
         for (int p = 0; p < 7; ++p)
            out.push_back(last[p]); // what the block leaves in each register
      };
      if (check)
         reaching(reachBefore);

      // give the ranges free registers, keeping ranges on the same register apart
      int busyUntil[7];
      for (int p = 0; p < 7; ++p)
         busyUntil[p] = -1;
      size_t rr = 0;
      for (Range &r : done) {
         int pick = -1;
         for (size_t k = 0; k < freeIds.size(); ++k) {
            const int p = freeIds[(rr + k) % freeIds.size()];
            if (busyUntil[p] < r.start) {
               pick = p;
               rr += k + 1;
               break;
            }
         }
         if (pick < 0)
            continue;
         busyUntil[pick] = r.end;
         LValue *v = new_LValue(fn, FILE_PREDICATE);
         v->reg.size = 1;
         v->reg.data.id = pick;
         r.def->setDef(r.d, v);
         for (auto &u : r.uses)
            u.first->setSrc(u.second, v);
      }
      if (check) {
         std::vector<const Instruction *> after;
         reaching(after);
         // registers that were free may now hold renamed values at the end: only compare the original ones
         bool bad = after.size() != reachBefore.size();
         for (size_t k = 0; !bad && k + 7 < after.size(); ++k)
            bad = after[k] != reachBefore[k];
         for (int p = 0; p < 7 && !bad; ++p)
            if (used[p])
               bad = after[after.size() - 7 + p] != reachBefore[reachBefore.size() - 7 + p];
         if (bad)
            fprintf(stderr, "PRED RENAME MISMATCH bb %i\n", bb->getId());
      }
   }
   return true;
}

// uam: a list scheduler run after register allocation. Within each run of a basic block between instructions that
// must stay in place (fixed, flow, join), instructions are reordered so that a result is used as late as the
// dependencies allow: the instruction picked at each cycle is the ready one with the longest latency-weighted path
// to the end of the run, so long-latency fetches start early and independent work fills their latency. Register
// dependencies (isCommutationLegal) and memory order (isMemoryOrdered) are kept.
class PostRaScheduler : public Pass
{
private:
   virtual bool visit(BasicBlock *);
   void schedule(BasicBlock *, std::vector<Instruction *> &, Instruction *before);
};

static int
schedValueUnits(const Value *v)
{
   return v->reg.file == FILE_GPR ? (v->reg.size + 3) / 4 : 1;
}

static bool
schedOverlap(const Value *a, const Value *b)
{
   if (!a || !b || a->reg.file != b->reg.file || a->reg.data.id < 0 || b->reg.data.id < 0)
      return false;
   if (a->reg.file != FILE_GPR && a->reg.file != FILE_PREDICATE && a->reg.file != FILE_FLAGS &&
       a->reg.file != FILE_ADDRESS)
      return false;
   int a0 = a->reg.data.id, a1 = a0 + schedValueUnits(a);
   int b0 = b->reg.data.id, b1 = b0 + schedValueUnits(b);
   return a0 < b1 && b0 < a1;
}

// whether b reads something a writes
static bool
schedReadsResult(const Instruction *a, const Instruction *b)
{
   for (int d = 0; a->defExists(d); ++d)
      for (int s = 0; b->srcExists(s); ++s) {
         if (schedOverlap(a->getDef(d), b->getSrc(s)))
            return true;
         // indirect addresses
         for (int k = 0; k < 2; ++k)
            if (b->src(s).isIndirect(k) && schedOverlap(a->getDef(d), b->getIndirect(s, k)))
               return true;
      }
   if (b->predSrc >= 0)
      for (int d = 0; a->defExists(d); ++d)
         if (schedOverlap(a->getDef(d), b->getPredicate()))
            return true;
   return false;
}

// cycles from a's issue until its result can be read, for ordering decisions (the hardware waits are set later)
static int
schedResultLatency(const Target *targ, const Instruction *a)
{
   if (a->asTex())
      return 150;
   switch (a->op) {
   case OP_LOAD:
      if (a->src(0).getFile() == FILE_MEMORY_CONST)
         return 20;
      if (a->src(0).getFile() == FILE_MEMORY_SHARED)
         return 30;
      return 100;
   case OP_VFETCH:
   case OP_PFETCH:
   case OP_AFETCH:
   case OP_LINTERP:
   case OP_PINTERP:
   case OP_RCP:
   case OP_RSQ:
   case OP_EX2:
   case OP_LG2:
   case OP_SIN:
   case OP_COS:
   case OP_SQRT:
      return 20;
   default:
      return targ->getLatency(a);
   }
}

// uam: whether a 32-bit integer value is a boolean, 0 or ~0: a comparison's integer result or logic on booleans
static bool
isBoolValue(Value *v, int depth)
{
   Instruction *i = v->getUniqueInsn();
   if (!i || depth > 6 || typeSizeof(i->dType) != 4 || i->predSrc >= 0)
      return false;
   switch (i->op) {
   case OP_SET: case OP_SET_AND: case OP_SET_OR: case OP_SET_XOR:
      return i->defExists(0) && i->getDef(0)->reg.file == FILE_GPR && !isFloatType(i->dType);
   case OP_AND: case OP_OR: case OP_XOR:
      return !i->src(0).mod && !i->src(1).mod && isBoolValue(i->getSrc(0), depth + 1) &&
             isBoolValue(i->getSrc(1), depth + 1);
   case OP_NOT:
      return !i->src(0).mod && isBoolValue(i->getSrc(0), depth + 1);
   case OP_MOV:
      return isBoolValue(i->getSrc(0), depth + 1);
   default:
      return false;
   }
}

// uam: whether a 32-bit integer value is 0, 1 or -1 (any of them meaning true when nonzero): booleans, constants,
// |b|, -b and logic on such values, also through phis. For these, (a & b) != 0 is a != 0 && b != 0.
static bool
isBoolLike(Value *v, int depth)
{
   if (depth > 6)
      return false;
   ImmediateValue *imm = v->asImm();
   if (imm)
      return imm->reg.data.s32 >= -1 && imm->reg.data.s32 <= 1;
   Instruction *i = v->getUniqueInsn();
   if (!i || typeSizeof(i->dType) != 4 || i->predSrc >= 0 || !i->defExists(0) || i->defExists(1) ||
       i->getDef(0)->reg.file != FILE_GPR)
      return false;
   switch (i->op) {
   case OP_SET: case OP_SET_AND: case OP_SET_OR: case OP_SET_XOR:
      return !isFloatType(i->dType);
   case OP_AND: case OP_OR:
      return !i->src(0).mod && !i->src(1).mod && isBoolLike(i->getSrc(0), depth + 1) &&
             isBoolLike(i->getSrc(1), depth + 1);
   case OP_NOT:
      return !i->src(0).mod && isBoolValue(i->getSrc(0), depth + 1);
   case OP_ABS: case OP_NEG:
      return !isFloatType(i->dType) && !i->src(0).mod && isBoolLike(i->getSrc(0), depth + 1);
   case OP_MOV:
      return !i->src(0).mod && isBoolLike(i->getSrc(0), depth + 1);
   case OP_PHI:
      for (int s = 0; i->srcExists(s); ++s)
         if (!isBoolLike(i->getSrc(s), depth + 1))
            return false;
      return true;
   default:
      return false;
   }
}

// uam: a branch on (a | b) != 0 or (a & b) != 0 of integer booleans (code that keeps conditions in registers, as
// decompiled shaders do) tests the register made by the logic op, so every comparison feeding it is first turned
// into a register value and the result back into a predicate. This rebuilds the test as one chain of comparisons
// combined through the predicate input of SET_AND / SET_OR (FSETP/ISETP ... AND/OR P): leaves that are comparisons
// compare their own sources, other leaves compare the register with 0.
class BoolTestBuilder
{
public:
   BoolTestBuilder(BuildUtil *b) : bld(b), cmpLeaves(0) { }

   // predicate for (v != 0), or (v == 0) when inv, combined with comb by combOp (OP_SET_AND / OP_SET_OR) if comb
   Value *build(Value *v, bool inv, operation combOp, Value *comb, int depth)
   {
      Instruction *d = depth < 6 ? v->getUniqueInsn() : NULL;
      if (d && d->predSrc < 0 && typeSizeof(d->dType) == 4 && d->defExists(0) && !d->defExists(1) &&
          d->getDef(0)->reg.file == FILE_GPR) {
         if (isLeafCmp(d))
            return leafCmp(d, inv, combOp, comb);
         if ((d->op == OP_OR || d->op == OP_AND) && !d->src(0).mod && !d->src(1).mod &&
             (d->op == OP_OR || (isBoolLike(d->getSrc(0), 0) && isBoolLike(d->getSrc(1), 0)))) {
            // a | b: a || b; a & b: a && b; with inv (De Morgan) the leaves invert and the operator swaps
            const operation logic = (d->op == OP_OR) != inv ? OP_SET_OR : OP_SET_AND;
            if (!comb || combOp == logic) {
               Value *x = build(d->getSrc(1), inv, logic, comb, depth + 1);
               return build(d->getSrc(0), inv, logic, x, depth + 1);
            }
         }
         if ((d->op == OP_ABS || d->op == OP_NEG) && !isFloatType(d->dType) && !d->src(0).mod)
            return build(d->getSrc(0), inv, combOp, comb, depth + 1);
         if (d->op == OP_NOT && !d->src(0).mod && isBoolValue(d->getSrc(0), 0))
            return build(d->getSrc(0), !inv, combOp, comb, depth + 1);
      }
      return leafZero(v, inv, combOp, comb);
   }

   // a dry run: how many leaves are comparisons (no instructions are made)
   int countCmpLeaves(Value *v, bool inv, operation combOp, bool hasComb, int depth)
   {
      Instruction *d = depth < 6 ? v->getUniqueInsn() : NULL;
      if (d && d->predSrc < 0 && typeSizeof(d->dType) == 4 && d->defExists(0) && !d->defExists(1) &&
          d->getDef(0)->reg.file == FILE_GPR) {
         if (isLeafCmp(d))
            return 1;
         if ((d->op == OP_OR || d->op == OP_AND) && !d->src(0).mod && !d->src(1).mod &&
             (d->op == OP_OR || (isBoolLike(d->getSrc(0), 0) && isBoolLike(d->getSrc(1), 0)))) {
            const operation logic = (d->op == OP_OR) != inv ? OP_SET_OR : OP_SET_AND;
            if (!hasComb || combOp == logic)
               return countCmpLeaves(d->getSrc(1), inv, logic, true, depth + 1) +
                      countCmpLeaves(d->getSrc(0), inv, logic, true, depth + 1);
         }
         if ((d->op == OP_ABS || d->op == OP_NEG) && !isFloatType(d->dType) && !d->src(0).mod)
            return countCmpLeaves(d->getSrc(0), inv, combOp, hasComb, depth + 1);
         if (d->op == OP_NOT && !d->src(0).mod && isBoolValue(d->getSrc(0), 0))
            return countCmpLeaves(d->getSrc(0), !inv, combOp, hasComb, depth + 1);
      }
      return 0;
   }

private:
   static bool isLeafCmp(const Instruction *d)
   {
      if (d->op != OP_SET || !d->asCmp() || d->srcExists(2) || isFloatType(d->dType) ||
          d->src(0).isIndirect(0) || d->src(1).isIndirect(0) || d->src(0).isIndirect(1) || d->src(1).isIndirect(1))
         return false;
      const CondCode cc = d->asCmp()->getCondition();
      return (cc & 7) != CC_FL && (cc & 7) != CC_TR && cc < CC_NO;
   }

   Value *leafCmp(Instruction *d, bool inv, operation combOp, Value *comb)
   {
      CondCode cc = d->asCmp()->getCondition();
      if (inv)
         cc = static_cast<CondCode>(isFloatType(d->sType) ? (cc ^ 0xf) : (cc ^ 7)); // NaN: !(a < b) is a >= b unordered
      Value *p = bld->getSSA(1, FILE_PREDICATE);
      CmpInstruction *c = bld->mkCmp(comb ? combOp : OP_SET, cc, TYPE_U32, p, d->sType, d->getSrc(0), d->getSrc(1),
                                     comb);
      c->src(0).mod = d->src(0).mod;
      c->src(1).mod = d->src(1).mod;
      c->ftz = d->ftz;
      c->dnz = d->dnz;
      c->subOp = d->subOp;
      ++cmpLeaves;
      return p;
   }

   Value *leafZero(Value *v, bool inv, operation combOp, Value *comb)
   {
      // a constant leaf: true in an AND chain and false in an OR chain leave the chain as it is; otherwise the
      // constant goes second (0 != c), as a comparison's first source cannot be a nonzero immediate, and constant
      // folding can still take it
      Value *p = bld->getSSA(1, FILE_PREDICATE);
      if (ImmediateValue *imm = v->asImm()) {
         const bool t = (imm->reg.data.u32 != 0) != inv;
         if (comb && t == (combOp == OP_SET_AND))
            return comb;
         bld->mkCmp(comb ? combOp : OP_SET, inv ? CC_EQ : CC_NE, TYPE_U32, p, TYPE_U32, bld->mkImm(0u), v, comb);
         return p;
      }
      bld->mkCmp(comb ? combOp : OP_SET, inv ? CC_EQ : CC_NE, TYPE_U32, p, TYPE_U32, v, bld->mkImm(0u), comb);
      return p;
   }

   BuildUtil *bld;
public:
   int cmpLeaves;
};

// uam: !b of a boolean is materialized as NOT for every use and then turned into a predicate with SET ne r, 0. For a
// boolean b, NOT(b) != 0 is b == 0 (and NOT(b) == 0 is b != 0), so the comparison reads b with the opposite condition
// and the NOT goes away.
class BoolNotFold : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

bool
BoolNotFold::visit(BasicBlock *bb)
{
   for (Instruction *i = bb->getEntry(); i; i = i->next) {
      if (i->op != OP_SET || !i->asCmp() || isFloatType(i->sType) || typeSizeof(i->sType) != 4 || i->predSrc >= 0)
         continue;
      CmpInstruction *cmp = i->asCmp();
      // the predicates made for a branch on a register are SET neu 0, r: for integers the unordered forms are the same
      const CondCode cc = cmp->getCondition();
      const bool ne = cc == CC_NE || cc == CC_NEU;
      if (!ne && cc != CC_EQ && cc != CC_EQU)
         continue;
      if (i->src(0).mod || i->src(1).mod || (i->srcExists(2)))
         continue;
      ImmediateValue imm;
      int s;
      if (i->src(1).getImmediate(imm) && imm.reg.data.u32 == 0)
         s = 0;
      else if (i->src(0).getImmediate(imm) && imm.reg.data.u32 == 0)
         s = 1;
      else
         continue;
      Instruction *n = i->getSrc(s)->getUniqueInsn();
      if (!n || n->op != OP_NOT || n->src(0).mod || n->predSrc >= 0 || typeSizeof(n->dType) != 4 ||
          !isBoolValue(n->getSrc(0), 0))
         continue;
      i->setSrc(s, n->getSrc(0));
      // when the result only predicates instructions, keep the condition and invert their predicate sense instead:
      // the comparison then matches every other conversion of the same boolean and CSE keeps one
      bool onlyPredicates = i->defExists(0) && i->getDef(0)->reg.file == FILE_PREDICATE && !i->defExists(1);
      if (onlyPredicates)
         for (Value::UseIterator u = i->getDef(0)->uses.begin(); u != i->getDef(0)->uses.end(); ++u) {
            Instruction *user = (*u)->getInsn();
            if (user->predSrc < 0 || user->getPredicate() != i->getDef(0) ||
                (user->cc != CC_P && user->cc != CC_NOT_P) || (*u) != &user->src(user->predSrc))
               onlyPredicates = false;
         }
      if (onlyPredicates) {
         for (Value::UseIterator u = i->getDef(0)->uses.begin(); u != i->getDef(0)->uses.end(); ++u) {
            Instruction *user = (*u)->getInsn();
            user->cc = user->cc == CC_P ? CC_NOT_P : CC_P;
         }
      } else {
         cmp->setCondition(ne ? CC_EQ : CC_NE);
      }
   }

   // A branch on a boolean made by a comparison tests the register again (SET ne b, 0 into a predicate) while the
   // instructions predicated on the same condition use the comparison itself: compare the original sources directly
   // (with the opposite condition for b == 0) so that PredicateCSE keeps a single predicate.
   for (Instruction *i = bb->getEntry(); i; i = i->next) {
      if (i->op != OP_SET || !i->asCmp() || isFloatType(i->sType) || typeSizeof(i->sType) != 4 || i->predSrc >= 0 ||
          !i->defExists(0) || i->defExists(1) || i->getDef(0)->reg.file != FILE_PREDICATE || i->srcExists(2) ||
          i->src(0).mod || i->src(1).mod)
         continue;
      const CondCode cc = i->asCmp()->getCondition();
      const bool ne = cc == CC_NE || cc == CC_NEU;
      if (!ne && cc != CC_EQ && cc != CC_EQU)
         continue;
      ImmediateValue imm;
      int s;
      if (i->src(1).getImmediate(imm) && imm.reg.data.u32 == 0)
         s = 0;
      else if (i->src(0).getImmediate(imm) && imm.reg.data.u32 == 0)
         s = 1;
      else
         continue;
      Instruction *b = i->getSrc(s)->getUniqueInsn();
      if (!b || b->op != OP_SET || !b->asCmp() || b->predSrc >= 0 || b->srcExists(2) || !b->defExists(0) ||
          b->defExists(1) || b->getDef(0)->reg.file != FILE_GPR || isFloatType(b->dType) ||
          typeSizeof(b->dType) != 4 || b->src(0).isIndirect(1) || b->src(1).isIndirect(1))
         continue;
      CondCode bcc = b->asCmp()->getCondition();
      if ((bcc & 7) == CC_FL || (bcc & 7) == CC_TR || bcc >= CC_NO)
         continue;
      if (!ne)
         bcc = static_cast<CondCode>(isFloatType(b->sType) ? (bcc ^ 0xf) : (bcc ^ 7)); // NaN: !(a < b) is a >= b unordered
      i->setSrc(0, b->src(0));
      i->setSrc(1, b->src(1));
      i->sType = b->sType;
      i->ftz = b->ftz;
      i->dnz = b->dnz;
      i->subOp = b->subOp;
      i->asCmp()->setCondition(bcc);
   }

   // Tests of logic on integer booleans: (a | b) != 0, (a & b) != 0 and their == 0 forms become one chain of
   // comparisons combined through predicates (see BoolTestBuilder); the logic ops die when nothing else reads them.
   if (!getenv("UAM_NO_BOOL_LOGIC_PREDS")) {
      BuildUtil bld(func->getProgram());
      for (Instruction *i = bb->getEntry(); i; i = i->next) {
         if (i->op != OP_SET || !i->asCmp() || isFloatType(i->sType) || typeSizeof(i->sType) != 4 || i->predSrc >= 0 ||
             !i->defExists(0) || i->defExists(1) || i->getDef(0)->reg.file != FILE_PREDICATE || i->srcExists(2) ||
             i->src(0).mod || i->src(1).mod || i->getPredicate())
            continue;
         const CondCode cc = i->asCmp()->getCondition();
         const bool ne = cc == CC_NE || cc == CC_NEU;
         if (!ne && cc != CC_EQ && cc != CC_EQU)
            continue;
         ImmediateValue imm;
         int s;
         if (i->src(1).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 0;
         else if (i->src(0).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 1;
         else
            continue;
         Instruction *d = i->getSrc(s)->getUniqueInsn();
         if (!d || (d->op != OP_OR && d->op != OP_AND))
            continue;
         BoolTestBuilder tb(&bld);
         if (tb.countCmpLeaves(i->getSrc(s), !ne, OP_SET, false, 0) == 0)
            continue;
         bld.setPosition(i, false);
         Value *p = tb.build(i->getSrc(s), !ne, OP_SET, NULL, 0);
         i->def(0).replace(p, false); // i is left dead for DeadCodeElim
      }
   }

   // A test of a logic result, SET ne/eq (a & b), 0 into a predicate (bit tests of flags, mostly), costs a second
   // instruction and its latency: LOP writes the predicate itself (LOP.NZ, as the reference compiler does). The
   // register result stays, for any other reader. Only within a block, so the predicate does not live longer.
   if (!getenv("UAM_NO_LOP_PREDICATE")) {
      for (Instruction *i = bb->getEntry(); i; i = i->next) {
         if (i->op != OP_SET || !i->asCmp() || isFloatType(i->sType) || typeSizeof(i->sType) != 4 || i->predSrc >= 0 ||
             !i->defExists(0) || i->defExists(1) || i->getDef(0)->reg.file != FILE_PREDICATE || i->srcExists(2) ||
             i->src(0).mod || i->src(1).mod)
            continue;
         // only the nonzero test: the reference compiler never sets the zero one (predicate field value 2), and a
         // branch on it went wrong on hardware in some pixels, differently on each run
         const CondCode cc = i->asCmp()->getCondition();
         const bool ne = cc == CC_NE || cc == CC_NEU;
         if (!ne)
            continue;
         ImmediateValue imm;
         int s;
         if (i->src(1).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 0;
         else if (i->src(0).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 1;
         else
            continue;
         Instruction *d = i->getSrc(s)->getUniqueInsn();
         if (!d || d->bb != bb || (d->op != OP_AND && d->op != OP_OR && d->op != OP_XOR) || d->predSrc >= 0 ||
             d->defExists(1) || !d->defExists(0) || d->flagsDef >= 0 || d->flagsSrc >= 0 || d->fixed ||
             typeSizeof(d->dType) != 4 || isFloatType(d->sType) || d->srcExists(2) || d->subOp ||
             d->getDef(0)->reg.file != FILE_GPR || d->src(0).getFile() != FILE_GPR)
            continue;
         bool mods = false;
         for (int k = 0; k < 2; ++k)
            if (d->src(k).mod & Modifier(0xffu & ~(unsigned)NV50_IR_MOD_NOT))
               mods = true;
         if (mods)
            continue;
         // the predicate output exists only in the 20-bit immediate form, not in LOP32I
         if (d->src(1).getFile() == FILE_IMMEDIATE) {
            const int32_t v = d->getSrc(1)->asImm()->reg.data.s32;
            if (v > 0x7ffff || v < -0x80000)
               continue;
         } else if (d->src(1).getFile() != FILE_GPR && d->src(1).getFile() != FILE_MEMORY_CONST) {
            continue;
         }
         Value *p = new_LValue(func, FILE_PREDICATE);
         p->reg.size = 1;
         d->setDef(1, p);
         d->subOp = NV50_IR_SUBOP_LOP_PRED_NZ;
         i->def(0).replace(p, false); // i is left dead for DeadCodeElim
      }
   }

   return true;
}

// uam: a branch on a boolean converts it to a predicate in its own block, so one boolean tested by many ifs is compared
// again for each. A comparison into a predicate identical to one in a dominating position (same operation, condition,
// types and SSA sources) uses that predicate instead.
class PredicateCSE : public Pass
{
private:
   virtual bool visit(Function *);
};

static bool
samePredicateSet(const Instruction *a, const Instruction *b)
{
   if (a->op != b->op || a->dType != b->dType || a->sType != b->sType || a->asCmp()->setCond != b->asCmp()->setCond ||
       a->subOp != b->subOp || a->ftz != b->ftz)
      return false;
   for (int s = 0;; ++s) {
      if (a->srcExists(s) != b->srcExists(s))
         return false;
      if (!a->srcExists(s))
         return true;
      if (a->src(s).mod != b->src(s).mod || a->src(s).isIndirect(0) || b->src(s).isIndirect(0))
         return false;
      const Value *x = a->getSrc(s), *y = b->getSrc(s);
      if (x == y)
         continue;
      if (x->asImm() && y->asImm() && x->reg.data.u64 == y->reg.data.u64)
         continue;
      return false;
   }
}

bool
PredicateCSE::visit(Function *fn)
{
   std::vector<Instruction *> sets;
   for (IteratorRef it = fn->cfg.iteratorDFS(true); !it->end(); it->next()) {
      BasicBlock *bb = BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get()));
      for (Instruction *i = bb->getEntry(); i; i = i->next)
         if (i->op == OP_SET && i->asCmp() && i->predSrc < 0 && i->defExists(0) && !i->defExists(1) &&
             i->getDef(0)->reg.file == FILE_PREDICATE && !i->fixed)
            sets.push_back(i);
   }
   for (size_t b = 0; b < sets.size(); ++b) {
      Instruction *j = sets[b];
      if (!j)
         continue;
      // a zero test of a logic result whose LOP already writes that test (BoolNotFold) reuses its predicate
      if (!isFloatType(j->sType) && typeSizeof(j->sType) == 4 && !j->srcExists(2) && !j->src(0).mod &&
          !j->src(1).mod) {
         const CondCode cc = j->asCmp()->getCondition();
         const bool ne = cc == CC_NE || cc == CC_NEU, eq = cc == CC_EQ || cc == CC_EQU;
         ImmediateValue imm;
         int s = -1;
         if (j->src(1).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 0;
         else if (j->src(0).getImmediate(imm) && imm.reg.data.u32 == 0)
            s = 1;
         Instruction *d = s >= 0 && (ne || eq) ? j->getSrc(s)->getUniqueInsn() : NULL;
         if (d && (d->op == OP_AND || d->op == OP_OR || d->op == OP_XOR) && d->defExists(1) &&
             d->getDef(1)->reg.file == FILE_PREDICATE &&
             d->subOp == (ne ? NV50_IR_SUBOP_LOP_PRED_NZ : NV50_IR_SUBOP_LOP_PRED_Z)) {
            bool before = false;
            if (d->bb == j->bb) {
               for (Instruction *k = d->next; k; k = k->next)
                  if (k == j) { before = true; break; }
            } else {
               before = j->bb->dominatedBy(d->bb);
            }
            if (before) {
               j->def(0).replace(d->getDef(1), false);
               delete_Instruction(prog, j);
               sets[b] = NULL;
               continue;
            }
         }
      }
      for (size_t a = 0; a < sets.size(); ++a) {
         Instruction *i = sets[a];
         if (!i || i == j || !samePredicateSet(i, j))
            continue;
         bool before = false;
         if (i->bb == j->bb) {
            for (Instruction *k = i->next; k; k = k->next)
               if (k == j) { before = true; break; }
         } else {
            before = j->bb->dominatedBy(i->bb);
         }
         if (!before)
            continue;
         j->def(0).replace(i->getDef(0), false);
         delete_Instruction(prog, j);
         sets[b] = NULL;
         break;
      }
   }
   return true;
}

// uam: an if/else whose then part is too long to flatten keeps a branch to the else part, and when that part is a
// register copy or two (from resolving phis) the then part ends with a branch over it. The few instructions of a block
// reached only by a conditional branch run predicated by that branch's condition right before it instead, and the
// branch goes where that block went: the block is left empty and the branch over it is dropped at emission.
class PostRaPredicateTarget : public Pass
{
private:
   virtual bool visit(BasicBlock *);
};

bool
PostRaPredicateTarget::visit(BasicBlock *bb)
{
   Instruction *bra = bb->getExit();
   if (!bra || bra->op != OP_BRA || !bra->asFlow() || bra->predSrc < 0 || bra->join || bra->fixed ||
       (bra->cc != CC_P && bra->cc != CC_NOT_P))
      return true;
   Value *pred = bra->getPredicate();
   if (!pred || pred->reg.file != FILE_PREDICATE)
      return true;
   BasicBlock *t = bra->asFlow()->target.bb;
   if (!t || t == bb || t->cfg.incidentCount() != 1 || t->joinAt)
      return true;
   // the branch must split into two different blocks: the fall-through path may not reach the target
   int outs = 0;
   for (Graph::EdgeIterator ei = bb->cfg.outgoing(); !ei.end(); ei.next()) {
      ++outs;
      if (ei.getType() == Graph::Edge::BACK)
         return true;
   }
   if (outs != 2)
      return true;
   const Target *targ = prog->getTarget();
   int n = 0;
   Instruction *tail = NULL;
   for (Instruction *i = t->getEntry(); i; i = i->next) {
      if (i->asFlow()) {
         // only an unconditional branch may end it
         if (i->next || i->op != OP_BRA || i->predSrc >= 0 || i->join || i->fixed)
            return true;
         tail = i;
         break;
      }
      if (i->getPredicate() || i->join || i->fixed || i->isNop() || !targ->mayPredicate(i, pred) || ++n > 3)
         return true;
      for (int d = 0; i->defExists(d); ++d)
         if (i->getDef(d)->reg.file == FILE_PREDICATE || i->getDef(d)->reg.file == FILE_FLAGS)
            return true;
   }
   if (n == 0)
      return true;
   Instruction *next;
   for (Instruction *i = t->getEntry(); i && i != tail; i = next) {
      next = i->next;
      t->remove(i);
      i->setPredicate(bra->cc, pred);
      bb->insertBefore(bra, i);
   }
   if (tail) {
      // the branch now goes where the emptied block went: the graph must say so, later passes (merging blocks
      // that only fall into each other) rely on every branch to a block being one of its incoming edges
      BasicBlock *to = tail->asFlow()->target.bb;
      bra->asFlow()->target.bb = to;
      delete_Instruction(prog, tail);
   }
   return true;
}

// uam: flattening predicates the body of short conditionals but leaves every one a separate block, run one after the
// other with no branch between them. Each block boundary stops the scheduler, and the scheduling data waits for every
// dependency barrier on entry to a block. A block whose predecessors all fall into it from the blocks just merged
// (no branch other than a fall-through to it, which goes) is moved into them.
class PostRaMergeChains : public Pass
{
private:
   virtual bool visit(Function *);
};

bool
PostRaMergeChains::visit(Function *fn)
{
   std::vector<BasicBlock *> order;
   for (IteratorRef it = fn->cfg.iteratorCFG(); !it->end(); it->next())
      order.push_back(BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get())));
   // flattening redirects branches to blocks that only branch on (tryPropagateBranch) without updating the graph:
   // count the flow instructions that target each block, not only its incoming edges
   std::map<BasicBlock *, int> targeted;
   for (size_t b = 0; b < order.size(); ++b)
      for (Instruction *i = order[b]->getEntry(); i; i = i->next)
         if (i->asFlow() && i->asFlow()->target.bb && !i->asFlow()->builtin)
            ++targeted[i->asFlow()->target.bb];
   BasicBlock *cur = NULL;
   std::set<BasicBlock *> chain;
   for (size_t b = 0; b < order.size(); ++b) {
      BasicBlock *bb = order[b];
      bool merge = cur != NULL;
      Instruction *exit = cur ? cur->getExit() : NULL;
      Instruction *fallBra = NULL;
      if (merge && exit && exit->asFlow()) {
         if (exit->op == OP_BRA && exit->predSrc < 0 && !exit->join && !exit->fixed && exit->asFlow()->target.bb == bb)
            fallBra = exit;
         else
            merge = false;
      }
      if (merge && targeted[bb] > (fallBra ? 1 : 0))
         merge = false;
      if (merge)
         for (Graph::EdgeIterator ei = bb->cfg.incident(); !ei.end(); ei.next())
            if (!chain.count(BasicBlock::get(ei.getNode())) || ei.getType() == Graph::Edge::BACK)
               merge = false;
      if (merge)
         for (Instruction *i = bb->getEntry(); i; i = i->next)
            if (i->join || i->op == OP_JOIN || i->op == OP_PHI)
               merge = false;
      if (!merge) {
         cur = bb;
         chain.clear();
         chain.insert(bb);
         continue;
      }
      if (fallBra)
         delete_Instruction(prog, fallBra);
      Instruction *next;
      for (Instruction *i = bb->getEntry(); i; i = next) {
         next = i->next;
         bb->remove(i);
         cur->insertTail(i);
      }
      chain.insert(bb);
   }
   return true;
}

// uam: after flattening, every if on the same boolean converts it to a predicate again: ISETP p0, r5, 0 repeated
// once per branch, each a full predicate latency. An instruction without side effects that repeats an earlier one
// (same operation, sources and destination registers), with none of those written in between, is dropped. Flattened
// conditionals stay separate blocks, so this runs over chains of blocks in emission order: a block continues the chain
// when all its predecessors are in it and nothing but a fall-through branch was crossed.
class PostRaRedundantElim : public Pass
{
private:
   virtual bool visit(Function *);
};

static bool
redundantCandidate(const Instruction *i)
{
   if (!i->defExists(0) || i->defExists(1) || i->predSrc >= 0 || i->flagsDef >= 0 || i->flagsSrc >= 0 ||
       i->fixed || i->join || i->asFlow() || i->asTex() || i->exit)
      return false;
   switch (i->op) {
   case OP_SET: case OP_SET_AND: case OP_SET_OR: case OP_SET_XOR: case OP_SLCT: case OP_SELP:
   case OP_ADD: case OP_SUB: case OP_MUL: case OP_MAD: case OP_FMA: case OP_SHLADD:
   case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT: case OP_NEG: case OP_ABS:
   case OP_MIN: case OP_MAX: case OP_CVT: case OP_SAT: case OP_FLOOR: case OP_CEIL: case OP_TRUNC:
   case OP_EXTBF: case OP_INSBF: case OP_POPCNT: case OP_BFIND: case OP_PERMT:
      break;
   case OP_LOAD:
      if (i->src(0).getFile() != FILE_MEMORY_CONST)
         return false;
      break;
   default:
      return false;
   }
   for (int d = 0; i->defExists(d); ++d)
      for (int s = 0; i->srcExists(s); ++s)
         if (schedOverlap(i->getDef(d), i->getSrc(s)))
            return false;
   return true;
}

static bool
redundantSame(const Instruction *a, const Instruction *b)
{
   if (!a->isActionEqual(b) || a->postFactor != b->postFactor || a->precise != b->precise)
      return false;
   if (!a->getDef(0)->equals(b->getDef(0), false))
      return false;
   for (int s = 0;; ++s) {
      if (a->srcExists(s) != b->srcExists(s))
         return false;
      if (!a->srcExists(s))
         break;
      if (a->src(s).mod != b->src(s).mod || !a->getSrc(s)->equals(b->getSrc(s), false))
         return false;
      for (int k = 0; k < 2; ++k) {
         const bool ia = a->src(s).isIndirect(k), ib = b->src(s).isIndirect(k);
         if (ia != ib || (ia && !a->getIndirect(s, k)->equals(b->getIndirect(s, k), false)))
            return false;
      }
   }
   return true;
}

bool
PostRaRedundantElim::visit(Function *fn)
{
   std::vector<BasicBlock *> order;
   for (IteratorRef it = fn->cfg.iteratorCFG(); !it->end(); it->next())
      order.push_back(BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get())));
   std::vector<Instruction *> live;
   std::set<BasicBlock *> chain;
   for (size_t b = 0; b < order.size(); ++b) {
      BasicBlock *bb = order[b];
      for (Graph::EdgeIterator ei = bb->cfg.incident(); !ei.end(); ei.next())
         if (!chain.count(BasicBlock::get(ei.getNode()))) {
            live.clear();
            chain.clear();
            break;
         }
      chain.insert(bb);
      BasicBlock *following = b + 1 < order.size() ? order[b + 1] : NULL;
      Instruction *next;
      for (Instruction *i = bb->getEntry(); i; i = next) {
         next = i->next;
         if (redundantCandidate(i)) {
            bool gone = false;
            for (size_t k = 0; k < live.size(); ++k)
               if (redundantSame(live[k], i)) {
                  delete_Instruction(prog, i);
                  gone = true;
                  break;
               }
            if (gone)
               continue;
         }
         if (i->asFlow() && i->op == OP_BRA && i->predSrc < 0 && !i->join && following &&
             i->asFlow()->target.bb == following)
            continue; // a fall-through the emitter drops
         if (i->asFlow() || i->fixed || i->op == OP_CALL) {
            // a branch may skip the blocks that follow, so none of them can be relied on at its target: this block
            // leaves the chain too, and its successors start a new one
            live.clear();
            chain.clear();
            continue;
         }
         // anything i writes ends the candidates that read or produce it
         for (size_t k = 0; k < live.size();) {
            bool hit = false;
            for (int d = 0; i->defExists(d) && !hit; ++d) {
               hit = schedOverlap(i->getDef(d), live[k]->getDef(0));
               for (int s = 0; live[k]->srcExists(s) && !hit; ++s) {
                  hit = schedOverlap(i->getDef(d), live[k]->getSrc(s));
                  for (int x = 0; x < 2 && !hit; ++x)
                     if (live[k]->src(s).isIndirect(x))
                        hit = schedOverlap(i->getDef(d), live[k]->getIndirect(s, x));
               }
            }
            if (hit) {
               live[k] = live.back();
               live.pop_back();
            } else {
               ++k;
            }
         }
         if (redundantCandidate(i))
            live.push_back(i);
      }
   }
   return true;
}

void
PostRaScheduler::schedule(BasicBlock *bb, std::vector<Instruction *> &insns, Instruction *before)
{
   const int n = insns.size();
   if (n < 3)
      return;
   const Target *targ = prog->getTarget();
   // edges: lat[i][j] >= 0 when j must follow i (result latency for a read, 1 otherwise)
   std::vector<std::vector<std::pair<int, int> > > succ(n);
   std::vector<int> npred(n, 0);
   for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
         Instruction *a = insns[i], *b = insns[j];
         // isCommutationLegal does not see the registers of indirect addresses: schedReadsResult does, both ways
         const bool raw = schedReadsResult(a, b);
         if (!raw && !schedReadsResult(b, a) && a->isCommutationLegal(b) && !isMemoryOrdered(a, b))
            continue;
         succ[i].push_back(std::make_pair(j, raw ? schedResultLatency(targ, a) : 1));
         ++npred[j];
      }
   std::vector<int> prio(n, 0);
   // uam: what a discard's condition needs comes first too (the discard's weight passes up to it)
   static const bool lateDiscardPrio = getenv("UAM_DISCARD_FENCE") != NULL;
   for (int i = n - 1; i >= 0; --i) {
      int p = !lateDiscardPrio && insns[i]->op == OP_DISCARD ? 1 << 16 : 1;
      for (size_t k = 0; k < succ[i].size(); ++k)
         p = MAX2(p, succ[i][k].second + prio[succ[i][k].first]);
      prio[i] = p;
   }
   // at most a few results tracked by dependency barriers pending at once (see PreRaScheduler)
   std::vector<bool> usesBar(n, false);
   for (int i = 0; i < n; ++i)
      usesBar[i] = schedUsesBarrier(insns[i]) && insns[i]->defExists(0);
   std::vector<int> pending;
   std::vector<int> ready(n, 0), order;
   std::vector<bool> done(n, false);
   int cycle = 0;
   for (int step = 0; step < n; ++step) {
      int best = -1;
      bool bestOk = false;
      for (int i = 0; i < n; ++i) {
         if (done[i] || npred[i])
            continue;
         // uam: a discard goes as soon as its condition is computed, even if that waits for the comparison: a warp
         // whose threads are all discarded then fetches and computes nothing more (NVIDIA's compiler does the same)
         static const bool lateDiscard = getenv("UAM_DISCARD_FENCE") != NULL;
         if (!lateDiscard && insns[i]->op == OP_DISCARD) {
            best = i;
            break;
         }
         const bool ok = !usesBar[i] || schedBarrierRoom(pending, insns, i);
         if (best < 0 || ok != bestOk) {
            if (best < 0 || ok)
               best = i, bestOk = ok;
            continue;
         }
         const bool ri = ready[i] <= cycle, rb = ready[best] <= cycle;
         if (ri != rb) {
            if (ri)
               best = i;
         } else if (ri) {
            if (prio[i] > prio[best])
               best = i;
         } else if (ready[i] < ready[best] || (ready[i] == ready[best] && prio[i] > prio[best])) {
            best = i;
         }
      }
      assert(best >= 0);
      cycle = MAX2(cycle, ready[best]) + 1;
      done[best] = true;
      order.push_back(best);
      for (size_t k = 0; k < pending.size();)
         if (schedReadsResult(insns[pending[k]], insns[best]))
            pending.erase(pending.begin() + k);
         else
            ++k;
      if (usesBar[best])
         pending.push_back(best);
      for (size_t k = 0; k < succ[best].size(); ++k) {
         const int j = succ[best][k].first;
         --npred[j];
         ready[j] = MAX2(ready[j], cycle - 1 + succ[best][k].second);
      }
   }
   bool same = true;
   for (int i = 0; i < n; ++i)
      same = same && order[i] == i;
   if (same)
      return;
   for (int i = 0; i < n; ++i)
      bb->remove(insns[i]);
   for (int i = 0; i < n; ++i) {
      if (before)
         bb->insertBefore(before, insns[order[i]]);
      else
         bb->insertTail(insns[order[i]]);
   }
}

bool
PostRaScheduler::visit(BasicBlock *bb)
{
   std::vector<Instruction *> run;
   Instruction *next;
   // uam: a discard is fixed, but only its order against writes and fences matters (isMemoryOrdered): it may move
   static const bool lateDiscard = getenv("UAM_DISCARD_FENCE") != NULL;
   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;
      const bool movableDiscard = !lateDiscard && i->op == OP_DISCARD && !i->join;
      if ((i->fixed && !movableDiscard) || i->join || i->asFlow() || i->op == OP_PHI || i->op == OP_UNION) {
         schedule(bb, run, i);
         run.clear();
         continue;
      }
      run.push_back(i);
   }
   schedule(bb, run, NULL);
   return true;
}

// uam: the same list scheduling before register allocation, on SSA values: after allocation a register written again
// orders every reader of its old value before the new write, and those false dependencies keep dependent ALU work
// back to back. Here only true dependencies (a value read after its definition), memory order and instructions that
// must stay in place limit the order.
class PreRaScheduler : public Pass
{
private:
   virtual bool visit(BasicBlock *);
   void schedule(BasicBlock *, std::vector<Instruction *> &, Instruction *before);
};

static bool
preRaSame(const Value *a, const Value *b)
{
   if (!a || !b)
      return false;
   if (a == b)
      return true;
   // values already bound to a register (fixed inputs and outputs)
   if (a->reg.data.id >= 0 && b->reg.data.id >= 0 && !a->asImm() && !b->asImm() && !a->asSym() && !b->asSym())
      return schedOverlap(a, b);
   return false;
}

static bool
preRaReads(const Instruction *a, const Instruction *b)
{
   for (int d = 0; a->defExists(d); ++d) {
      const Value *v = a->getDef(d);
      for (int s = 0; b->srcExists(s); ++s) {
         if (preRaSame(v, b->getSrc(s)))
            return true;
         for (int k = 0; k < 2; ++k)
            if (b->src(s).isIndirect(k) && preRaSame(v, b->getIndirect(s, k)))
               return true;
      }
   }
   return false;
}

static bool
preRaWritesSame(const Instruction *a, const Instruction *b)
{
   for (int d = 0; a->defExists(d); ++d)
      for (int c = 0; b->defExists(c); ++c)
         if (preRaSame(a->getDef(d), b->getDef(c)))
            return true;
   return false;
}

static int
preRaUnits(const Value *v)
{
   return v->reg.file == FILE_GPR && const_cast<Value *>(v)->asLValue() && v->reg.data.id < 0 ? (v->reg.size + 3) / 4 : 0;
}

void
PreRaScheduler::schedule(BasicBlock *bb, std::vector<Instruction *> &insns, Instruction *before)
{
   const int n = insns.size();
   static const int maxRun = getenv("UAM_PRERA_MAX_RUN") ? atoi(getenv("UAM_PRERA_MAX_RUN")) : 8000;
   if (n < 3 || n > maxRun)
      return;
   const Target *targ = prog->getTarget();
   const clock_t tdbg0 = clock();
   std::vector<std::vector<std::pair<int, int> > > succ(n);
   std::vector<int> npred(n, 0);
   {
      // uam: dependencies in linear time: the same value through its last writer and the readers since, and pairwise
      // only between the few instructions that touch memory or registers already bound (whose values can overlap
      // without being the same value)
      std::vector<std::pair<int, int> > pairs;
      std::unordered_map<const Value *, std::pair<int, std::vector<int> > > track;
      std::vector<int> special;
      for (int j = 0; j < n; ++j) {
         Instruction *b = insns[j];
         bool isSpecial = getMemoryOrderClass(b) != MEMORY_NONE;
         for (int s = 0; b->srcExists(s); ++s) {
            for (int k = -1; k < 2; ++k) {
               const Value *v = k < 0 ? b->getSrc(s) : b->src(s).isIndirect(k) ? b->getIndirect(s, k) : NULL;
               if (!v)
                  continue;
               if (v->reg.data.id >= 0 && !v->asImm() && !v->asSym())
                  isSpecial = true;
               std::unordered_map<const Value *, std::pair<int, std::vector<int> > >::iterator t = track.find(v);
               if (t == track.end())
                  t = track.insert(std::make_pair(v, std::make_pair(-1, std::vector<int>()))).first;
               if (t->second.first >= 0)
                  pairs.push_back(std::make_pair(t->second.first, j));
               t->second.second.push_back(j);
            }
         }
         for (int d = 0; b->defExists(d); ++d) {
            const Value *v = b->getDef(d);
            if (v->reg.data.id >= 0)
               isSpecial = true;
            std::unordered_map<const Value *, std::pair<int, std::vector<int> > >::iterator ti = track.find(v);
            if (ti == track.end())
               ti = track.insert(std::make_pair(v, std::make_pair(-1, std::vector<int>()))).first;
            std::pair<int, std::vector<int> > &t = ti->second;
            {
               if (t.first >= 0)
                  pairs.push_back(std::make_pair(t.first, j));
               for (size_t r = 0; r < t.second.size(); ++r)
                  if (t.second[r] != j)
                     pairs.push_back(std::make_pair(t.second[r], j));
            }
            t.first = j;
            t.second.clear();
         }
         if (isSpecial) {
            for (size_t k = 0; k < special.size(); ++k) {
               Instruction *a = insns[special[k]];
               if (preRaReads(a, b) || preRaReads(b, a) || preRaWritesSame(a, b) || isMemoryOrdered(a, b))
                  pairs.push_back(std::make_pair(special[k], j));
            }
            special.push_back(j);
         }
      }
      std::sort(pairs.begin(), pairs.end());
      pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
      for (size_t k = 0; k < pairs.size(); ++k) {
         const int i = pairs[k].first, j = pairs[k].second;
         if (i >= j)
            continue;
         const bool raw = preRaReads(insns[i], insns[j]);
         succ[i].push_back(std::make_pair(j, raw ? schedResultLatency(targ, insns[i]) : 1));
         ++npred[j];
      }
   }
   const clock_t tdbg1 = clock();
   std::vector<int> prio(n, 0);
   for (int i = n - 1; i >= 0; --i) {
      int p = 1;
      for (size_t k = 0; k < succ[i].size(); ++k)
         p = MAX2(p, succ[i][k].second + prio[succ[i][k].first]);
      prio[i] = p;
   }

   // register pressure: the GPR values read in the run, how many reads in the run each has left, and whether it is
   // live after the run (read elsewhere). The order may not need more registers at once than the original order.
   std::map<const Value *, int> left;
   std::set<const Value *> liveOut, defined;
   std::set<const Instruction *> inRun(insns.begin(), insns.end());
   for (int i = 0; i < n; ++i) {
      for (int s = 0; insns[i]->srcExists(s); ++s)
         if (preRaUnits(insns[i]->getSrc(s)))
            ++left[insns[i]->getSrc(s)];
      for (int d = 0; insns[i]->defExists(d); ++d) {
         const Value *v = insns[i]->getDef(d);
         if (!preRaUnits(v))
            continue;
         defined.insert(v);
         for (std::unordered_set<ValueRef *>::const_iterator u = v->uses.begin(); u != v->uses.end(); ++u)
            if (!inRun.count((*u)->getInsn()))
               liveOut.insert(v);
      }
   }
   for (std::map<const Value *, int>::iterator it = left.begin(); it != left.end(); ++it)
      if (!defined.count(it->first)) {
         // defined before the run: live after it if read anywhere outside the run
         for (std::unordered_set<ValueRef *>::const_iterator u = it->first->uses.begin(); u != it->first->uses.end(); ++u)
            if (!inRun.count((*u)->getInsn()))
               liveOut.insert(it->first);
      }
   int live0 = 0;
   for (std::map<const Value *, int>::iterator it = left.begin(); it != left.end(); ++it)
      if (!defined.count(it->first))
         live0 += preRaUnits(it->first);
   // the change in live registers when i issues, given the reads left
   std::map<const Value *, int> rem;
   struct Delta {
      static int of(const Instruction *i, std::map<const Value *, int> &rem, const std::set<const Value *> &liveOut)
      {
         int d = 0;
         for (int c = 0; i->defExists(c); ++c)
            d += preRaUnits(i->getDef(c));
         for (int s = 0; i->srcExists(s); ++s) {
            const Value *v = i->getSrc(s);
            if (!preRaUnits(v) || liveOut.count(v))
               continue;
            bool first = true;
            for (int t = 0; t < s; ++t)
               if (i->getSrc(t) == v)
                  first = false;
            int k = 0;
            for (int t = 0; i->srcExists(t); ++t)
               if (i->getSrc(t) == v)
                  ++k;
            if (first && rem[v] == k)
               d -= preRaUnits(v);
         }
         return d;
      }
      static void issue(const Instruction *i, std::map<const Value *, int> &rem)
      {
         for (int s = 0; i->srcExists(s); ++s)
            if (preRaUnits(i->getSrc(s)))
               --rem[i->getSrc(s)];
      }
   };
   rem = left;
   int live = live0, limit = live0;
   for (int i = 0; i < n; ++i) {
      live += Delta::of(insns[i], rem, liveOut);
      Delta::issue(insns[i], rem);
      limit = MAX2(limit, live);
   }
   rem = left;
   live = live0;
   // uam: an order that needs more than the budget (code decompiled in another compiler's machine order can keep
   // hundreds of values live) is scheduled down to the budget: past it, the scheduler picks what frees registers
   static const int reduceTo = getenv("UAM_PRERA_REDUCE_TO") ? atoi(getenv("UAM_PRERA_REDUCE_TO")) : 0;
   const int target = reduceTo ? reduceTo : prog->driver->preRaBudget;
   bool reduce = prog->driver->preRaBudget && limit > target && !prog->driver->preRaNoReduce &&
                 !getenv("UAM_PRERA_NO_REDUCE");
   std::vector<int> order;
   if (reduce) {
    int bestPeak = INT_MAX;
    bool latencyKept = false;
    static const bool noLatency = getenv("UAM_PRERA_REDUCE_NO_LATENCY") != NULL;
    for (int variant = noLatency ? 1 : 2; variant >= 0; --variant) {
      // bottom-up: from the end of the run, an instruction can be placed once everything that depends on it is;
      // placing it ends its results' lives and starts its sources'. While the live values fit the budget the
      // original order is kept (the latest instruction left); past it, the one adding the fewest live values.
      std::vector<int> left(n);
      std::unordered_map<const Value *, bool> isLive;
      int liveNow = 0;
      for (std::set<const Value *>::const_iterator v = liveOut.begin(); v != liveOut.end(); ++v)
         isLive[*v] = true, liveNow += preRaUnits(*v);
      std::vector<int> avail, stamp(n, 0);
      int clockNow = 0;
      for (int i = 0; i < n; ++i) {
         left[i] = succ[i].size();
         if (!left[i])
            avail.push_back(i);
      }
      std::vector<std::vector<std::pair<int, int> > > pred(n);
      for (int i = 0; i < n; ++i)
         for (size_t k = 0; k < succ[i].size(); ++k)
            pred[succ[i][k].first].push_back(std::make_pair(i, succ[i][k].second));
      // variant 2: an instruction is placed no closer above its readers than its result latency, unless the live
      // values grow past the budget by more than a little
      std::vector<int> readyAt(n, 0);
      int bottomCycle = 0;
      std::vector<int> rev;
      int peak = liveNow;
      while (!avail.empty()) {
         int best = -1, bestDelta = 0;
         for (size_t k = 0; k < avail.size(); ++k) {
            const Instruction *in = insns[avail[k]];
            int d = 0;
            for (int c = 0; in->defExists(c); ++c)
               if (isLive.count(in->getDef(c)) && isLive[in->getDef(c)])
                  d -= preRaUnits(in->getDef(c));
            for (int s2 = 0; in->srcExists(s2); ++s2) {
               const Value *v = in->getSrc(s2);
               if (!preRaUnits(v) || (isLive.count(v) && isLive[v]))
                  continue;
               bool dup = false;
               for (int t = 0; t < s2; ++t)
                  dup |= in->getSrc(t) == v;
               if (!dup)
                  d += preRaUnits(v);
            }
            bool take;
            const bool timely = readyAt[avail[k]] <= bottomCycle;
            const bool bestTimely = best >= 0 && readyAt[best] <= bottomCycle;
            if (best < 0)
               take = true;
            else if (variant == 2 && timely != bestTimely && liveNow <= target + 16)
               take = timely;
            else if (variant == 2 && !timely && !bestTimely && liveNow <= target + 16)
               take = readyAt[avail[k]] < readyAt[best] || (readyAt[avail[k]] == readyAt[best] && avail[k] > best);
            else if (liveNow + bestDelta <= target && liveNow + d <= target)
               take = avail[k] > best;
            else
               // depth first: of equal cost, the one that became placeable last (finishes one subtree before the
               // next starts)
               take = d < bestDelta || (d == bestDelta && (variant ? (stamp[avail[k]] > stamp[best] ||
                                                                      (stamp[avail[k]] == stamp[best] && avail[k] > best))
                                                           : avail[k] > best));
            if (take)
               best = avail[k], bestDelta = d;
         }
         const Instruction *in = insns[best];
         for (int c = 0; in->defExists(c); ++c)
            if (isLive.count(in->getDef(c)) && isLive[in->getDef(c)])
               isLive[in->getDef(c)] = false, liveNow -= preRaUnits(in->getDef(c));
         for (int s2 = 0; in->srcExists(s2); ++s2) {
            const Value *v = in->getSrc(s2);
            if (preRaUnits(v) && !(isLive.count(v) && isLive[v]))
               isLive[v] = true, liveNow += preRaUnits(v);
         }
         avail.erase(std::find(avail.begin(), avail.end(), best));
         rev.push_back(best);
         peak = MAX2(peak, liveNow);
         for (size_t k = 0; k < pred[best].size(); ++k) {
            const int pi = pred[best][k].first;
            readyAt[pi] = MAX2(readyAt[pi], bottomCycle + pred[best][k].second);
            if (!--left[pi])
               avail.push_back(pi), stamp[pi] = ++clockNow;
         }
         ++bottomCycle;
      }
      assert((int)rev.size() == n);
      // the latency-keeping order is preferred whenever it reaches the reduction; else the lower peak
      if (latencyKept)
         continue;
      if (variant == 2 ? peak * 4 <= limit * 3 : peak < bestPeak) {
         bestPeak = peak;
         order.assign(rev.rbegin(), rev.rend());
         latencyKept = variant == 2;
      }
    }
    // the bottom-up order gives up latency (a texture result read right after the fetch): only worth it when it
    // needs far fewer registers than the original order (a quarter less at least), else the usual order is used
    if (bestPeak * 4 > limit * 3) {
       reduce = false;
       order.clear();
    } else {
       nv50_ir_prera_reduced = true;
    }
   }
   limit = MAX2(limit, (int)prog->driver->preRaBudget);

   // the hardware tracks variable-latency results with 6 dependency barriers: more such results pending at once share
   // barriers, and a wait on a shared barrier waits for all of them. Keep the pending ones (issued, result not read
   // yet) under a limit.
   std::vector<bool> usesBar(n, false);
   for (int i = 0; i < n; ++i)
      if (schedUsesBarrier(insns[i]))
         for (int d = 0; insns[i]->defExists(d); ++d)
            if (insns[i]->def(d).getFile() == FILE_GPR || insns[i]->def(d).getFile() == FILE_PREDICATE)
               usesBar[i] = true;
   std::vector<int> pending;

   std::vector<int> ready(n, 0);
   std::vector<bool> done(n, false);
   // the instructions whose predecessors have all issued, in original order
   std::vector<int> avail;
   for (int i = 0; i < n; ++i)
      if (!npred[i])
         avail.push_back(i);
   int cycle = 0;
   for (int step = 0; step < (reduce ? 0 : n); ++step) {
      int best = -1, bestDelta = 0;
      bool bestFits = false;
      for (size_t a = 0; a < avail.size(); ++a) {
         const int i = avail[a];
         const int d = Delta::of(insns[i], rem, liveOut);
         const bool fits = live + d <= limit && (!usesBar[i] || schedBarrierRoom(pending, insns, i));
         if (best < 0) {
            best = i, bestDelta = d, bestFits = fits;
            continue;
         }
         bool take;
         if (fits != bestFits) {
            take = fits;
         } else if (!fits) {
            take = d < bestDelta || (d == bestDelta && prio[i] > prio[best]);
         } else {
            const bool ri = ready[i] <= cycle, rb = ready[best] <= cycle;
            if (ri != rb)
               take = ri;
            else if (ri)
               take = prio[i] > prio[best];
            else
               take = ready[i] < ready[best] || (ready[i] == ready[best] && prio[i] > prio[best]);
         }
         if (take)
            best = i, bestDelta = d, bestFits = fits;
      }
      assert(best >= 0);
      avail.erase(std::find(avail.begin(), avail.end(), best));
      live += bestDelta;
      Delta::issue(insns[best], rem);
      cycle = MAX2(cycle, ready[best]) + 1;
      done[best] = true;
      order.push_back(best);
      for (size_t k = 0; k < pending.size();)
         if (preRaReads(insns[pending[k]], insns[best]))
            pending.erase(pending.begin() + k);
         else
            ++k;
      if (usesBar[best])
         pending.push_back(best);
      for (size_t k = 0; k < succ[best].size(); ++k) {
         const int j = succ[best][k].first;
         if (!--npred[j])
            avail.insert(std::lower_bound(avail.begin(), avail.end(), j), j);
         ready[j] = MAX2(ready[j], cycle - 1 + succ[best][k].second);
      }
   }
   if (getenv("UAM_PRERA_TIME"))
      fprintf(stderr, "prera n=%d deps %ld ms total %ld ms\n", n, (long)((tdbg1 - tdbg0) * 1000 / CLOCKS_PER_SEC),
              (long)((clock() - tdbg0) * 1000 / CLOCKS_PER_SEC));
   bool same = true;
   for (int i = 0; i < n; ++i)
      same = same && order[i] == i;
   if (same)
      return;
   for (int i = 0; i < n; ++i)
      bb->remove(insns[i]);
   for (int i = 0; i < n; ++i) {
      if (before)
         bb->insertBefore(before, insns[order[i]]);
      else
         bb->insertTail(insns[order[i]]);
   }
}

bool
PreRaScheduler::visit(BasicBlock *bb)
{
   std::vector<Instruction *> run;
   Instruction *next;
   for (Instruction *i = bb->getEntry(); i; i = next) {
      next = i->next;
      if (i->fixed || i->join || i->asFlow() || i->op == OP_PHI || i->op == OP_UNION || i->op == OP_DISCARD ||
          i->op == OP_EXPORT || i->op == OP_NOP || i->op == OP_CONSTRAINT || i->op == OP_SPLIT || i->op == OP_MERGE ||
          i->predSrc >= 0) {
         schedule(bb, run, i);
         run.clear();
         continue;
      }
      run.push_back(i);
   }
   schedule(bb, run, NULL);
   return true;
}

bool
PostRADualIssue::visit(BasicBlock *bb)
{
   const Target *target = prog->getTarget();
   Instruction *i, *next, *check;

   for (i = bb->getEntry(); i; i = next) {
      next = i->next;

      if (!next || next->fixed || next->join || next->asFlow() || target->canDualIssue(i, next))
         continue;

      for (check = next->next; check; check = check->next) {
         // we can't move fixed, flow instructions and instruction marked as join
         if (!check || check->fixed || check->join || check->asFlow())
            break;

         if (isChainedCommutationLegal(i, check) && target->canDualIssue(i, check)) {
            while (check->prev != i)
               bb->permuteAdjacent(check->prev, check);
            next = check;
            break;
         }
      }
   }
   return true;
}

// =============================================================================

// uam: byte moves written with shifts and masks (endianness swaps of decompiled code: v << 24 | (v & 0xff00) << 8 |
// (v >> 8) & 0xff00 | v >> 24, half-word swaps, byte extractions combined) take a chain of dependent SHL/SHR/LOP. When
// every byte of an OR/ADD tree's result is a byte of one value or zero, one PRMT (byte permute) computes it.
class BytePermute : public Pass
{
private:
   virtual bool visit(BasicBlock *);
   struct Map { Value *base; int8_t b[4]; int ops; bool ok; };
   Map mapOf(Value *, int depth);
};

BytePermute::Map
BytePermute::mapOf(Value *v, int depth)
{
   Map m;
   m.base = NULL;
   m.ops = 0;
   m.ok = true;
   ImmediateValue *imm = v->asImm();
   Instruction *i = imm ? NULL : v->getUniqueInsn();
   if (!imm && i && i->op == OP_MOV && i->src(0).getFile() == FILE_IMMEDIATE && !i->src(0).mod && i->predSrc < 0)
      imm = i->getSrc(0)->asImm();
   if (imm) {
      m.ok = imm->reg.data.u32 == 0;
      for (int k = 0; k < 4; ++k)
         m.b[k] = -1;
      return m;
   }
   for (int k = 0; k < 4; ++k)
      m.b[k] = k;
   m.base = v;
   if (!i || depth > 8 || i->predSrc >= 0 || i->defExists(1) || typeSizeof(i->dType) != 4 ||
       isFloatType(i->dType) || i->src(0).mod || (i->srcExists(1) && i->src(1).mod) || (i->srcExists(2) && i->op != OP_PERMT) ||
       i->subOp || v->reg.file != FILE_GPR)
      return m;
   ImmediateValue c;
   switch (i->op) {
   case OP_SHL:
   case OP_SHR: {
      if (!i->src(1).getImmediate(c) || c.reg.data.u32 >= 32 || (c.reg.data.u32 & 7) ||
          (i->op == OP_SHR && isSignedType(i->dType)))
         return m;
      Map a = mapOf(i->getSrc(0), depth + 1);
      if (!a.ok)
         return m;
      const int n = c.reg.data.u32 / 8;
      Map r;
      r.base = a.base;
      r.ops = a.ops + 1;
      r.ok = true;
      for (int k = 0; k < 4; ++k) {
         const int from = i->op == OP_SHL ? k - n : k + n;
         r.b[k] = from >= 0 && from < 4 ? a.b[from] : -1;
      }
      return r;
   }
   case OP_AND: {
      int s = i->src(1).getImmediate(c) ? 0 : i->src(0).getImmediate(c) ? 1 : -1;
      if (s < 0)
         return m;
      for (int k = 0; k < 4; ++k) {
         const uint32_t byte = (c.reg.data.u32 >> (8 * k)) & 0xff;
         if (byte != 0 && byte != 0xff)
            return m;
      }
      Map a = mapOf(i->getSrc(s), depth + 1);
      if (!a.ok)
         return m;
      a.ops++;
      for (int k = 0; k < 4; ++k)
         if (!((c.reg.data.u32 >> (8 * k)) & 0xff))
            a.b[k] = -1;
      return a;
   }
   case OP_EXTBF: {
      // unsigned field extraction of whole bytes: src1 = width << 8 | offset
      if (isSignedType(i->dType) || !i->src(1).getImmediate(c))
         return m;
      const uint32_t off = c.reg.data.u32 & 0xff, w = (c.reg.data.u32 >> 8) & 0xff;
      if ((off & 7) || (w & 7) || !w || off + w > 32)
         return m;
      Map a = mapOf(i->getSrc(0), depth + 1);
      if (!a.ok)
         return m;
      Map r;
      r.base = a.base;
      r.ops = a.ops + 1;
      r.ok = true;
      for (int k = 0; k < 4; ++k)
         r.b[k] = k < (int)(w / 8) ? a.b[k + off / 8] : -1;
      return r;
   }
   case OP_PERMT: {
      // a permute built here from a smaller part of the same tree
      ImmediateValue z;
      if (!i->src(1).getImmediate(c) || !i->src(2).getImmediate(z) || z.reg.data.u32 != 0)
         return m;
      Map a = mapOf(i->getSrc(0), depth + 1);
      if (!a.ok)
         return m;
      Map r;
      r.base = a.base;
      r.ops = a.ops + 1;
      r.ok = true;
      for (int k = 0; k < 4; ++k) {
         const uint32_t n = (c.reg.data.u32 >> (4 * k)) & 0xf;
         if (n & 8)
            return m;
         r.b[k] = n < 4 ? a.b[n] : -1;
      }
      return r;
   }
   case OP_OR:
   case OP_ADD: {
      if (i->op == OP_ADD && (isFloatType(i->sType) || i->flagsDef >= 0 || i->flagsSrc >= 0 || i->saturate))
         return m;
      Map a = mapOf(i->getSrc(0), depth + 1), b = mapOf(i->getSrc(1), depth + 1);
      if (!a.ok || !b.ok)
         return m;
      bool aUsed = false, bUsed = false;
      for (int k = 0; k < 4; ++k) {
         aUsed |= a.b[k] >= 0;
         bUsed |= b.b[k] >= 0;
      }
      if (aUsed && bUsed && a.base != b.base)
         return m;
      Map r;
      r.base = aUsed ? a.base : b.base;
      r.ops = a.ops + b.ops + 1;
      r.ok = true;
      // a byte taken from both sides would add or merge bits: only disjoint bytes combine
      for (int k = 0; k < 4; ++k) {
         if (a.b[k] >= 0 && b.b[k] >= 0)
            return m;
         r.b[k] = a.b[k] >= 0 ? a.b[k] : b.b[k];
      }
      return r;
   }
   default:
      return m;
   }
}

bool
BytePermute::visit(BasicBlock *bb)
{
   if (getenv("UAM_NO_BYTE_PERMUTE"))
      return true;
   BuildUtil bld(func->getProgram());
   for (Instruction *i = bb->getEntry(); i; i = i->next) {
      if ((i->op != OP_OR && i->op != OP_ADD) || !i->defExists(0) || i->getDef(0)->reg.file != FILE_GPR)
         continue;
      Map r = mapOf(i->getDef(0), 0);
      if (r.base == i->getDef(0) || !r.base || r.base->reg.file != FILE_GPR || r.ops < 2)
         continue;
      uint32_t sel = 0;
      bool identity = true;
      for (int k = 0; k < 4; ++k) {
         sel |= (uint32_t)(r.b[k] >= 0 ? r.b[k] : 4) << (4 * k);
         identity &= r.b[k] == k;
      }
      if (identity)
         continue;
      bld.setPosition(i, false);
      Instruction *p = bld.mkOp3(OP_PERMT, TYPE_U32, i->getDef(0), r.base, bld.mkImm(sel), bld.mkImm(0u));
      p->subOp = 0;
      delete_Instruction(prog, i);
      i = p;
   }
   return true;
}

// uam: an invariant output must be computed the same way by every shader that computes it the same way, so its
// computation is kept exact (no contraction into MAD/FMA, no reassociation). The GLSL front end marks this per
// variable, which in code that reuses a few variables for everything (decompiled shaders) makes the whole shader
// precise. Here it is per value: exports of invariant outputs are marked precise by the front end, and every
// instruction their values come from (through phis too) becomes precise; everything else optimizes normally.
class InvariantSlice : public Pass
{
private:
   virtual bool visit(Function *);
};

bool
InvariantSlice::visit(Function *fn)
{
   std::vector<Instruction *> work;
   std::set<Instruction *> seen;
   for (IteratorRef it = fn->cfg.iteratorDFS(); !it->end(); it->next()) {
      BasicBlock *bb = BasicBlock::get(reinterpret_cast<Graph::Node *>(it->get()));
      for (Instruction *i = bb->getEntry(); i; i = i->next)
         if (i->op == OP_EXPORT && i->precise && seen.insert(i).second)
            work.push_back(i);
   }
   while (!work.empty()) {
      Instruction *i = work.back();
      work.pop_back();
      i->precise = 1;
      for (int s = 0; i->srcExists(s); ++s) {
         Value *v = i->getSrc(s);
         if (!v || v->reg.file == FILE_IMMEDIATE)
            continue;
         for (Value::DefIterator d = v->defs.begin(); d != v->defs.end(); ++d) {
            Instruction *def = (*d)->getInsn();
            if (def && seen.insert(def).second)
               work.push_back(def);
         }
      }
   }
   return true;
}

#define RUN_PASS(l, n, f)                       \
   if (level >= (l)) {                          \
      if (dbgFlags & NV50_IR_DEBUG_VERBOSE)     \
         INFO("PEEPHOLE: %s\n", #n);            \
      n pass;                                   \
      if (!pass.f(this))                        \
         return false;                          \
      if (getenv("UAM_PRINT_PASSES")) {         \
         INFO("--- after %s\n", #n);           \
         print();                               \
      }                                         \
   }

bool
Program::optimizeSSA(int level)
{
   RUN_PASS(0, InvariantSlice, run);
   RUN_PASS(1, DeadCodeElim, buryAll);
   RUN_PASS(1, CopyPropagation, run);
   RUN_PASS(1, MergeSplits, run);
   RUN_PASS(2, GlobalCSE, run);
   RUN_PASS(2, MergeInterpolations, run);
   RUN_PASS(1, LocalCSE, run);
   RUN_PASS(2, AlgebraicOpt, run);
   RUN_PASS(2, ModifierFolding, run); // before load propagation -> less checks
   RUN_PASS(1, ConstantFolding, foldAll);
   RUN_PASS(2, BytePermute, run);
   RUN_PASS(0, Split64BitOpPreRA, run);
   RUN_PASS(2, LateAlgebraicOpt, run);
   RUN_PASS(1, LoadPropagation, run);
   RUN_PASS(1, IndirectPropagation, run);
   RUN_PASS(2, BoolNotFold, run);
   RUN_PASS(2, PredicateCSE, run);
   RUN_PASS(2, LocalCSE, run); // uam: loads whose addresses IndirectPropagation rebuilt share them again
   RUN_PASS(2, MemoryOpt, run);
   RUN_PASS(2, LocalCSE, run);
   RUN_PASS(0, DeadCodeElim, buryAll);
   RUN_PASS(2, UniformBranchJoins, run);
   if (driver->preRaSched)
      RUN_PASS(2, PreRaScheduler, run);

   return true;
}

// uam: a work group memory barrier (MEMBAR.CTA) right before BAR.SYNC orders nothing the barrier does not: the
// barrier already makes every memory access a thread made before it visible to the group after it (NVIDIA's compiler
// emits none for memoryBarrierShared() or groupMemoryBarrier() followed by barrier()). Only arithmetic may stand
// between them; MEMBAR.GL (device scope) always stays. UAM_KEEP_MEMBAR_CTA=1 keeps them.
class MembarBeforeBarrier : public Pass
{
private:
   virtual bool visit(BasicBlock *bb)
   {
      static const bool keep = getenv("UAM_KEEP_MEMBAR_CTA") != NULL;
      if (keep)
         return true;
      Instruction *next;
      for (Instruction *i = bb->getEntry(); i; i = next) {
         next = i->next;
         if (i->op != OP_MEMBAR || i->predSrc >= 0 ||
             NV50_IR_SUBOP_MEMBAR_SCOPE(i->subOp) != NV50_IR_SUBOP_MEMBAR_CTA)
            continue;
         Instruction *j = i->next;
         while (j && j->op != OP_BAR && !j->asFlow() && !j->join && !j->fixed &&
                getMemoryOrderClass(j) == MEMORY_NONE)
            j = j->next;
         if (j && j->op == OP_BAR && j->subOp == NV50_IR_SUBOP_BAR_SYNC && j->predSrc < 0)
            delete_Instruction(prog, i);
      }
      return true;
   }
};

bool
Program::optimizePostRA(int level)
{
   RUN_PASS(1, MembarBeforeBarrier, run);
   RUN_PASS(2, FlatteningPass, run);
   RUN_PASS(2, PostRaLoadPropagation, run);
   RUN_PASS(2, PostRaCopyElim, run);
   RUN_PASS(2, PostRaPredicateTarget, run);
   RUN_PASS(2, PostRaMergeChains, run);
   RUN_PASS(2, PostRaRedundantElim, run);
   RUN_PASS(2, PostRaPredicateRename, run);
   RUN_PASS(2, PostRaScheduler, run);
   RUN_PASS(2, PostRADualIssue, run);

   return true;
}

}
