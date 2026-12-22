"""The cloth solver with two changes: a cloth's own (unstretched) shape is its pattern, and it can remember folds (at PATCH). Run once on the GPU host:
  python3 build_solver.py <folder of the unpacked release>      about 10 minutes

The release (st-tech/ppf-contact-solver 2026-12-11-12-23, Apache-2.0) takes a triangle's rest shape from where the cloth
stands at the start; its UV gives only the direction of the threads. We start three times (sew, wear, settle), so each
start made the stretch of the step before the cloth's new size: a tee hung with twice its weight in strain and the knit
kept what its sleeves had been pulled to (found 2026-12-12 by adding up the forces across a cut; ppf_tests.py had always
started flat, where the two are the same). A welded garment has no flat position for all its panels at once, so the rest
shape must come from each triangle's UV. Only the Rust driver is rebuilt; the release's own CUDA library is kept."""
import hashlib, os, pathlib, subprocess, sys
TAG, COMMIT = "2026-12-11-12-23", "8ad5e9a338f6a046459f49a808e83a38d6ff48b7"
_REST = "hinge_rest_angle([hinge[0], hinge[1], hinge[2], hinge[3]], bend_rest_v)\n            } else {"
_MASK = "    let bend_mask = &mesh.bend_rest_vertex_mask;\n"
PATCH = {
    "crates/ppf-cts-solver/src/builder.rs": [("""            let uv_dir = uv_e0 / lu0;
""", """            let uv_e1 = (uv_i.column(2) - uv_i.column(0)).map(f32::from);
            if (uv_e0[0] * uv_e1[1] - uv_e0[1] * uv_e1[0]).abs() > 0.0 {
                return (Matrix2::<f32>::new(uv_e0[0], uv_e1[0], uv_e0[1], uv_e1[1]), true);
            }
            let uv_dir = uv_e0 / lu0;
"""),
        # a fold line given a reference shape is unbent at a share of its angle there (held within 1.6 rad): creased cloth, ppf_crumple.py.
        # The share is read from a file, 1 without it; cloth without a reference shape is not touched
        (_REST, _REST.replace("bend_rest_v)", "bend_rest_v).clamp(-1.6, 1.6)\n                    * bend_memory")),
        (_MASK, _MASK + """    let bend_memory: f32 = std::fs::read_to_string("/content/bend_memory.txt")
        .map_or(1.0, |s| s.trim().parse().unwrap());
""")],
    "crates/ppf-cts-solver/src/main.rs": [("""        let face_area = triutils::face_areas(&mesh.vertex, &mesh.mesh.mesh.face);
""", """        let mut face_area = triutils::face_areas(&mesh.vertex, &mesh.mesh.mesh.face);
        if let Some(uv) = mesh.uv.as_ref() {
            for (a, u) in face_area.iter_mut().zip(uv.iter()) {
                let (p, q) = (u.column(1) - u.column(0), u.column(2) - u.column(0));
                let s = (p[0] * q[1] - p[1] * q[0]).abs() / 2.0;
                if s > 0.0 {
                    *a = s;
                }
            }
        }
""")],
    # the release's CUDA library is linked as it is, so no CUDA toolkit is needed and nothing of it is compiled or checked again
    "crates/ppf-cts-solver/build.rs": [("""            require_cuda_release(cpp_dir, &kernel_root_arg);
""", """            let _ = require_cuda_release;
"""), ("""        let output = make
            .arg(format!("-j{num_threads}"))
            .output()
""", """        let _ = (make, num_threads);
        std::fs::create_dir_all(Path::new(&out_dir).join("lib")).unwrap();
        let output = Command::new("sh")
            .arg("-c")
            .arg(format!("cp -L \\"$PPF_RELEASE_LIB\\"/libppfbe_cuda.so '{out_dir}/lib/'"))
            .output()
"""), ("""                println!("cargo:rustc-link-lib=dylib=simplelog");
""", ""), ("""        if backend == Backend::Cuda {
            // THE IMAGE THE GUARD READS""", """        if false {
            // THE IMAGE THE GUARD READS""")],
}


def mark(exe):
    """which program this is and which changes it was built with: ppf_cloth.patched() compares both"""
    return hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest() + " " + hashlib.sha256(repr((COMMIT, PATCH)).encode()).hexdigest()


def sh(cmd, **k):
    r = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **k)
    if r.returncode:
        raise SystemExit(cmd + "\n" + r.stdout[-4000:])
    return r.stdout


if __name__ == "__main__":
    rel = pathlib.Path(sys.argv[1]).resolve(); src = rel.parent / "ppf-contact-solver-src"; exe = rel / "target/cuda/release/ppf-contact-solver"; lib = next(rel.glob("bin/libppfbe_cuda.so")).parent
    sh(f"rm -rf '{src}'; git clone -q --depth 1 --branch {TAG} https://github.com/st-tech/ppf-contact-solver '{src}'"); got = sh(f"git -C {src} rev-parse HEAD").strip(); assert got == COMMIT, f"the tag now names another commit: {got}"
    for f, reps in PATCH.items():
        s = (src / f).read_text()
        for a, b in reps:
            assert s.count(a) == 1, f"{f}: the place to change is not there once: {a[:60]!r}"; s = s.replace(a, b)
        (src / f).write_text(s)
    env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin:") + os.environ["PATH"], PPF_RELEASE_LIB=str(lib), CARGO_TARGET_DIR=str(src / "target"))
    if subprocess.run("cargo --version", shell=True, env=env, capture_output=True).returncode:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", env=env)
    print(sh("cargo build --release --locked -p ppf-cts-solver --features cuda 2>&1 | tail -15", cwd=src, env=env))
    new = src / "target/release/ppf-contact-solver"; assert new.exists(), "nothing was built"; orig = exe.with_name(exe.name + ".release")
    if not orig.exists():
        exe.rename(orig)
    exe.write_bytes(new.read_bytes()); exe.chmod(0o755); exe.with_name("rest_from_uv.txt").write_text(mark(exe)); print("installed", exe)
