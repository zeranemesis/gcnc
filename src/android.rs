//! Android JNI bridge. Detached descriptors are transferred to Rust.
//! The proxy uses one serialized callback thread and releases its handle in onRelease.
use crate::{archive, collection, reader::Reader};
use jni_sys::{jbyteArray, jclass, jint, jlong, jstring, JNIEnv};
use std::{
    cell::RefCell,
    ffi::{CStr, CString},
    fs::File,
    io::{Seek, Write},
    os::fd::FromRawFd,
};

thread_local! {
    static JNI_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_err(e: impl ToString) {
    let msg = e.to_string();
    JNI_ERROR.with(|s| *s.borrow_mut() = msg);
}

fn clear_err() {
    JNI_ERROR.with(|s| s.borrow_mut().clear());
}

unsafe fn from_jstring(env: *mut JNIEnv, s: jstring) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let get = (**env).GetStringUTFChars?;
    let rel = (**env).ReleaseStringUTFChars?;
    let ptr = get(env, s, std::ptr::null_mut());
    if ptr.is_null() {
        return None;
    }
    let out = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    rel(env, s, ptr);
    Some(out)
}

unsafe fn to_jstring(env: *mut JNIEnv, s: &str) -> jstring {
    let Some(new_str) = (**env).NewStringUTF else {
        return std::ptr::null_mut();
    };
    let clean: String = s.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    match CString::new(clean) {
        Ok(c) => new_str(env, c.as_ptr()),
        Err(_) => std::ptr::null_mut(),
    }
}

struct JniReader {
    reader: Reader,
    scratch: Vec<u8>,
}

fn run_transform(
    mut input: File,
    mut output: File,
    mut side: Option<File>,
    id: jint,
    mode: jint,
    name: String,
) -> Result<(), Box<dyn std::error::Error>> {
    input.rewind()?;
    let t = crate::default_threads();
    match mode {
        2 => crate::recovery::protect(&mut input, &mut output)?,
        3 => crate::recovery::repair(
            &mut input,
            side.as_mut().ok_or("missing recovery file")?,
            &mut output,
        )?,
        1 => collection::pack_ncm_file(&mut output, name, input, t)?,
        0 => {
            let mut checked = crate::integrity::CheckedOutput::new(&mut output);
            if collection::detect(&mut input)? {
                collection::restore(&mut input, &mut checked, Some(id as usize), None, t)?;
            } else {
                if id != 0 {
                    return Err("single file only".into());
                }
                archive::unpack(&mut input, &mut checked, None, t)?;
            }
            checked.finish()?;
        }
        _ => return Err("unknown action".into()),
    }
    output.flush()?;
    output.sync_all()?;
    Ok(())
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_lastError(env: *mut JNIEnv, _: jclass) -> jstring {
    JNI_ERROR.with(|s| to_jstring(env, &s.borrow()))
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_transform(
    _: *mut JNIEnv,
    _: jclass,
    src: jint,
    dst: jint,
    id: jint,
    mode: jint,
) -> jint {
    clear_err();
    let input = File::from_raw_fd(src);
    let output = File::from_raw_fd(dst);
    let side = if mode == 3 && id >= 0 {
        Some(File::from_raw_fd(id))
    } else {
        None
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_transform(input, output, side, id, mode, "image".to_owned())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_err(e);
            -1
        }
        Err(_) => {
            set_err("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_transformNamed(
    env: *mut JNIEnv,
    _: jclass,
    src: jint,
    dst: jint,
    id: jint,
    mode: jint,
    name: jstring,
) -> jint {
    clear_err();
    let label = from_jstring(env, name)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "image".to_owned());
    let input = File::from_raw_fd(src);
    let output = File::from_raw_fd(dst);
    let side = if mode == 3 && id >= 0 {
        Some(File::from_raw_fd(id))
    } else {
        None
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_transform(input, output, side, id, mode, label)
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_err(e);
            -1
        }
        Err(_) => {
            set_err("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_verify(
    env: *mut JNIEnv,
    _: jclass,
    fd: jint,
    expected: jstring,
) -> jstring {
    clear_err();
    let exp = from_jstring(env, expected).filter(|s| !s.is_empty());
    let mut input = File::from_raw_fd(fd);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::integrity::verify_file(&mut input, exp.as_deref())
    })) {
        Ok(Ok(hash)) => to_jstring(env, &hash),
        Ok(Err(e)) => {
            set_err(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err("internal panic");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_metaSize(
    _: *mut JNIEnv,
    _: jclass,
    fd: jint,
    id: jint,
) -> jlong {
    clear_err();
    if id < 0 {
        set_err("invalid game");
        return -1;
    }
    let mut f = File::from_raw_fd(fd);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        Reader::inspect_file(&mut f).and_then(|games| {
            games
                .get(id as usize)
                .map(|(_, sz)| *sz as jlong)
                .ok_or_else(|| "invalid game".to_string())
        })
    })) {
        Ok(Ok(sz)) => sz,
        Ok(Err(e)) => {
            set_err(e);
            -1
        }
        Err(_) => {
            set_err("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_listJson(
    env: *mut JNIEnv,
    _: jclass,
    fd: jint,
) -> jstring {
    clear_err();
    let mut f = File::from_raw_fd(fd);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let games = Reader::inspect_file(&mut f)?;
        let mut out = String::from("[");
        for (i, (name, bytes)) in games.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            out.push_str(&i.to_string());
            out.push_str(",\"name\":\"");
            for ch in name.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if (c as u32) < 0x20 => out.push(' '),
                    c => out.push(c),
                }
            }
            out.push_str("\",\"bytes\":");
            out.push_str(&bytes.to_string());
            out.push('}');
        }
        out.push(']');
        Ok::<String, String>(out)
    }));
    match res {
        Ok(Ok(json)) => to_jstring(env, &json),
        Ok(Err(e)) => {
            set_err(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err("internal panic");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_open(
    _: *mut JNIEnv,
    _: jclass,
    fd: jint,
    id: jint,
) -> jlong {
    clear_err();
    let f = File::from_raw_fd(fd);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        Reader::open(f, id as usize).map(|reader| {
            Box::into_raw(Box::new(JniReader {
                reader,
                scratch: Vec::with_capacity(65536),
            })) as jlong
        })
    })) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_err(e);
            0
        }
        Err(_) => {
            set_err("internal panic");
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_length(
    _: *mut JNIEnv,
    _: jclass,
    h: jlong,
) -> jlong {
    let p = h as *const JniReader;
    p.as_ref().map(|r| r.reader.size() as jlong).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_close(_: *mut JNIEnv, _: jclass, h: jlong) {
    let p = h as *mut JniReader;
    if !p.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(p));
        }));
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_org_gcnc_App_read(
    env: *mut JNIEnv,
    _: jclass,
    h: jlong,
    off: jlong,
    len: jint,
    bytes: jbyteArray,
) -> jint {
    let p = h as *mut JniReader;
    if p.is_null()
        || bytes.is_null()
        || off < 0
        || len < 0
        || len > 1048576
        || len > ((**env).GetArrayLength.unwrap())(env, bytes)
    {
        return -1;
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let jr = &mut *p;
        let want = len as usize;
        if jr.scratch.len() < want {
            jr.scratch.resize(want, 0);
        }
        jr.reader.read_at(off as u64, &mut jr.scratch[..want])
    }));
    match res {
        Ok(Ok(n)) => {
            let n_i32 = n as jint;
            if n_i32 > 0 {
                let jr = &*p;
                ((**env).SetByteArrayRegion.unwrap())(
                    env,
                    bytes,
                    0,
                    n_i32,
                    jr.scratch.as_ptr().cast(),
                );
            }
            n_i32
        }
        Ok(Err(e)) => {
            set_err(e);
            -1
        }
        Err(_) => {
            set_err("internal panic");
            -1
        }
    }
}
