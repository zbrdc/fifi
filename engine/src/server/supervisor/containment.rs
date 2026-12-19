//! A worker set has one accountable PID. Enforce that at exec rather than
//! scanning a process tree after its root exits. This is a lifetime constraint
//! on trusted workers, not a sandbox for arbitrary binaries.
use std::process::Command;

#[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
pub(super) fn require_single_process(_: &mut Command) -> Result<(), String> {
    Err("memory_plan: worker-set process containment requires Linux x86-64".into())
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[allow(unsafe_code, reason = "child-only pre_exec and Linux seccomp ABI")]
pub(super) fn require_single_process(cmd: &mut Command) -> Result<(), String> {
    use std::mem::offset_of;
    use std::os::unix::process::CommandExt;

    const LOAD: u32 = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
    const EQ: u32 = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
    const SET: u32 = libc::BPF_JMP | libc::BPF_JSET | libc::BPF_K;
    const RET: u32 = libc::BPF_RET | libc::BPF_K;
    const DENY: u32 = libc::SECCOMP_RET_ERRNO | libc::EPERM as u32;
    const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
    const X32_SYSCALL_BIT: u32 = 0x4000_0000;
    let op = |code: u32, k, jt, jf| libc::sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    };
    let mut rules = [
        op(LOAD, offset_of!(libc::seccomp_data, arch) as u32, 0, 0),
        op(EQ, AUDIT_ARCH_X86_64, 1, 0),
        op(RET, DENY, 0, 0),
        op(LOAD, offset_of!(libc::seccomp_data, nr) as u32, 0, 0),
        op(SET, X32_SYSCALL_BIT, 0, 1),
        op(RET, DENY, 0, 0),
        op(EQ, libc::SYS_fork as u32, 0, 1),
        op(RET, DENY, 0, 0),
        op(EQ, libc::SYS_vfork as u32, 0, 1),
        op(RET, DENY, 0, 0),
        // clone3's flags are behind a user pointer. Tell libc to fall back
        // to clone, where the kernel supplies the actual flags to the filter.
        op(EQ, libc::SYS_clone3 as u32, 0, 1),
        op(RET, libc::SECCOMP_RET_ERRNO | libc::ENOSYS as u32, 0, 0),
        op(EQ, libc::SYS_clone as u32, 0, 3),
        op(LOAD, offset_of!(libc::seccomp_data, args) as u32, 0, 0),
        op(SET, libc::CLONE_THREAD as u32, 1, 0),
        op(RET, DENY, 0, 0),
        op(RET, libc::SECCOMP_RET_ALLOW, 0, 0),
    ];
    // SAFETY: only stack data, Linux syscalls and errno capture after fork.
    // The child owns the array and the kernel copies it before returning.
    // No allocator, locks, formatting or destructors in the hook. Failure
    // aborts spawn before the executable can see the grants.
    unsafe {
        cmd.pre_exec(move || {
            let program = libc::sock_fprog {
                len: rules.len() as u16,
                filter: rules.as_mut_ptr(),
            };
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1usize, 0usize, 0usize, 0usize) != 0
                || libc::syscall(
                    libc::SYS_seccomp,
                    libc::SECCOMP_SET_MODE_FILTER,
                    0u32,
                    &program,
                ) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(())
}

#[cfg(all(test, target_arch = "x86_64", target_pointer_width = "64"))]
#[test]
#[allow(unsafe_code, reason = "probe fork refusal in the filtered child")]
fn worker_set_contains_processes_but_allows_threads() {
    const CHILD: &str = "FIFI_CONTAINMENT_PROBE_CHILD";
    const SENTINEL: &str = "CONTAINMENT_PROBE_OK";
    if std::env::var_os(CHILD).is_some() {
        // Runs inside the filtered child: fork and process spawn are refused,
        // while creating a thread is allowed.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            unsafe { libc::_exit(1) };
        }
        assert_eq!(pid, -1, "fork must be refused by the process filter");
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM),
            "fork must fail with EPERM"
        );
        let spawn_error = Command::new("/bin/true")
            .status()
            .expect_err("process spawn must be refused by the process filter");
        assert_eq!(
            spawn_error.raw_os_error(),
            Some(libc::EPERM),
            "process spawn must fail with EPERM"
        );
        let joined = std::thread::spawn(|| 42u32).join().expect("thread join");
        assert_eq!(joined, 42);
        println!("{SENTINEL}");
        return;
    }
    // Re-exec this test in a filtered child, never in the test runner.
    let selector =
        "server::supervisor::containment::worker_set_contains_processes_but_allows_threads";
    let mut cmd = Command::new(std::env::current_exe().expect("current test binary"));
    cmd.args(["--exact", selector, "--nocapture"])
        .env(CHILD, "1");
    require_single_process(&mut cmd).unwrap();
    let output = cmd.output().expect("filtered child test run");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "filtered child failed: {text}");
    assert!(text.contains(SENTINEL), "sentinel missing: {text}");
    assert!(
        text.contains("1 passed"),
        "filtered child ran zero tests: {text}"
    );
    assert!(Command::new("/bin/true").status().unwrap().success());
}
