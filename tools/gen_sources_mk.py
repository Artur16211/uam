"""Writes sources.mk (uamlib's sources for Makefile builds) from the plain file lists of the meson.build
files, as CMakeLists.txt does. Paths start with $(UAM_DIR), the directory uam is in."""
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
srcs = ['source/compiler_iface.cpp', 'source/glsl_frontend.cpp', 'source/mini-os.c', 'source/tgsi_support.cpp',
        'uam_api.cpp', 'generated/glsl/glsl_parser.cpp', 'generated/glsl/glsl_lexer.cpp',
        'generated/glsl/glcpp/glcpp-parse.c', 'generated/glsl/glcpp/glcpp-lex.c', 'mesa-imported/glsl/glcpp/pp.c']
for sub in 'codegen tgsi util cso_cache glsl compiler program state_tracker main'.split():
    mb = open(os.path.join(HERE, 'mesa-imported', sub, 'meson.build')).read()
    for blk in re.findall(r"files\(([^)]*)\)", mb):
        for n in re.findall(r"'([^']+)'", blk):
            srcs.append('mesa-imported/%s/%s' % (sub, n))
srcs = [s for s in srcs if s.endswith(('.c', '.cpp'))]
for s in srcs:
    assert os.path.exists(os.path.join(HERE, s)), s
with open(os.path.join(HERE, 'sources.mk'), 'w', newline='\n') as f:
    f.write('# uamlib sources, written by tools/gen_sources_mk.py: set UAM_DIR before including\n')
    f.write('UAM_SRC := \\\n')
    f.write(' \\\n'.join('\t$(UAM_DIR)/' + s for s in srcs) + '\n')
print(len(srcs), 'sources')
