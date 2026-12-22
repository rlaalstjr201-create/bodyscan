"""build_solver.py with one more change: the unbent angle taken from a reference shape is multiplied by the number in
/content/bend_memory.txt (1 without the file), after being held within 1.6 rad.  python build_memory.py <release folder>"""
import runpy
import sys

import build_solver

OLD = "hinge_rest_angle([hinge[0], hinge[1], hinge[2], hinge[3]], bend_rest_v)\n            } else {"
NEW = OLD.replace("bend_rest_v)", "bend_rest_v).clamp(-1.6, 1.6)\n                    * bend_memory")
FN = "    let bend_mask = &mesh.bend_rest_vertex_mask;\n"
ADD = FN + ('    let bend_memory: f32 = std::fs::read_to_string("/content/bend_memory.txt")\n'
            "        .map_or(1.0, |s| s.trim().parse().unwrap());\n")
build_solver.PATCH["crates/ppf-cts-solver/src/builder.rs"] += [(OLD, NEW), (FN, ADD)]
if __name__ == "__main__":      # its own main, with the longer list
    src = open(build_solver.__file__, encoding="utf-8").read().split('if __name__ == "__main__":')[1]
    exec("if True:" + src, vars(build_solver))
