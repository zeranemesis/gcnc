use std::io::{self, Read, Write};
use std::process::{Child, Command, Stdio};
pub struct Pilot(Child);
impl Pilot {
    pub fn start() -> io::Result<Self> {
        let pilot_name = if cfg!(windows) {
            "gcnc-pilot.exe"
        } else {
            "gcnc-pilot"
        };
        let bin = std::env::current_exe()?.with_file_name(pilot_name);
        let mut device = Self(
            Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let lut: Vec<u8> = (-2048..=2048)
            .flat_map(|x| crate::fixed::sigmoid_q12(x).to_le_bytes())
            .collect();
        device.0.stdin.as_mut().unwrap().write_all(&lut)?;
        Ok(device)
    }
    pub fn run(&mut self, inputs: &[&[u8]]) -> io::Result<Vec<usize>> {
        let n = inputs.len();
        assert!(n <= 128);
        let mut buf = Vec::with_capacity(4 + n * 2052);
        buf.extend((n as u32).to_le_bytes());
        for x in inputs {
            buf.extend((x.len().min(2048) as u32).to_le_bytes());
        }
        for x in inputs {
            let start = buf.len();
            buf.extend(&x[..x.len().min(2048)]);
            buf.resize(start + 2048, 0);
        }
        let f = self.0.stdin.as_mut().unwrap();
        f.write_all(&buf)?;
        f.flush()?;
        let mut results = vec![0u8; 4 * n];
        self.0.stdout.as_mut().unwrap().read_exact(&mut results)?;
        let scores: Vec<_> = results
            .chunks_exact(4)
            .map(|a| u32::from_le_bytes(a.try_into().unwrap()) as usize)
            .collect();
        if std::env::var_os("GCNC_AUDIT_GPU").is_some() {
            for (x, &score) in inputs.iter().zip(&scores) {
                if crate::predict::encode(&x[..x.len().min(2048)]).len() != score {
                    return Err(io::Error::other("CPU/CUDA mismatch"));
                }
            }
        }
        Ok(scores)
    }
}
impl Drop for Pilot {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}
