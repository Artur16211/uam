// uam_api_test: compiles every shader of a directory in ONE process through uam_api.h (resident
// frontend) and compares the DKSH bytes with the files the uam tool wrote, one process per shader.
//   uam_api_test <shader dir> <reference dir>
// A shader is <name>.<stage> (vert, frag, comp, geom, tess_ctrl, tess_eval); its reference is
// <reference dir>/<name>.<stage>.dksh, missing when the tool failed (the API must fail too). A shader
// with a syntax error must fail with the error in its log, and the process must go on.
#include <dirent.h>

#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "uam_api.h"

static bool readFile(const std::string& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::stringstream s;
    s << f.rdbuf();
    out = s.str();
    return true;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <shader dir> <reference dir>\n", argv[0]);
        return 2;
    }
    static const std::map<std::string, uam::Stage> stages = {
        { "vert", uam::Stage::Vertex }, { "frag", uam::Stage::Fragment }, { "comp", uam::Stage::Compute },
        { "geom", uam::Stage::Geometry }, { "tess_ctrl", uam::Stage::TessCtrl },
        { "tess_eval", uam::Stage::TessEval },
    };
    std::vector<std::string> names;
    if (DIR* d = opendir(argv[1])) {
        while (dirent* e = readdir(d))
            if (e->d_name[0] != '.')
                names.push_back(e->d_name);
        closedir(d);
    }

    uam::init(true);
    unsigned same = 0, failedBoth = 0, bad = 0;
    for (const std::string& name : names) {
        size_t dot = name.rfind('.');
        auto st = dot == std::string::npos ? stages.end() : stages.find(name.substr(dot + 1));
        if (st == stages.end())
            continue;
        std::string glsl, ref;
        readFile(std::string(argv[1]) + "/" + name, glsl);
        bool hasRef = readFile(std::string(argv[2]) + "/" + name + ".dksh", ref);
        uam::Result r = uam::compile(st->second, glsl.c_str());
        if (!hasRef && !r.ok)
            failedBoth ++;
        else if (hasRef && r.ok && r.dksh.size() == ref.size() &&
            std::equal(r.dksh.begin(), r.dksh.end(), reinterpret_cast<const uint8_t*>(ref.data())))
            same ++;
        else {
            bad ++;
            std::printf("DIFF %s: api %s (%zu bytes), tool %s (%zu bytes)\n", name.c_str(), r.ok ? "ok" : "failed",
                r.dksh.size(), hasRef ? "ok" : "failed", ref.size());
        }
    }

    // a compile error fails the compile, with the reason in the log, and the next compile works
    uam::Result err = uam::compile(uam::Stage::Fragment, "#version 460\nvoid main() { this is not glsl; }\n");
    if (err.ok || err.log.find("error") == std::string::npos || !err.dksh.empty()) {
        bad ++;
        std::printf("FAIL syntax error: ok %d, log '%s'\n", (int)err.ok, err.log.c_str());
    }
    uam::Result after = uam::compile(uam::Stage::Fragment,
        "#version 460\nlayout (location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n");
    if (!after.ok || after.dksh.empty()) {
        bad ++;
        std::printf("FAIL compile after an error: log '%s'\n", after.log.c_str());
    }
    uam::shutdown();

    std::printf("SUMMARY %u same as the tool, %u failed in both, %u wrong\n", same, failedBoth, bad);
    return bad ? 1 : 0;
}
