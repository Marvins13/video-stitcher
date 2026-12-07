//! Background CPU detection for live capture.
//!
//! The synchronous detection path blocks the frame loop for the full
//! inference time (two cameras x ~160 ms with a CPU YOLO model on an
//! ARM board), so a live source drops from 30 fps to ~17 fps even at
//! a detection interval of 10. [`AsyncDetector`] moves the detector to
//! a worker thread: the frame loop copies the CPU planes of one stereo
//! frame into a reusable buffer, hands it over, and keeps rendering.
//! Results arrive a few frames later and replace the cached detections.
//!
//! At most one job is in flight. While the worker is busy, frames are
//! not submitted, so the effective detection rate adapts to the
//! inference time. Results describe a frame that is
//! `inference time` old; trackers and panners already smooth over
//! the detection interval, so this lag is of the same order.
//!
//! Only CPU-resident frames (`Yuv420p`, `Nv12`) are supported. Offline
//! paths keep the synchronous pipeline so their output stays
//! deterministic.

use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::thread::JoinHandle;

use crate::detect::detector::{
    CameraId, ChromaFormat, Detection, DetectorFrame, RawFrame, UnifiedDetector,
};
use crate::source::{FramePair, Nv12FramePair, StereoFrame};

/// Owned copy of a CPU-resident stereo frame, sent to the worker.
enum CpuStereo {
    Yuv420p(FramePair),
    Nv12(Nv12FramePair),
}

struct Job {
    frame: CpuStereo,
    width: u32,
    height: u32,
}

struct JobResult {
    detections: Vec<Detection>,
    /// The job's buffers, returned for reuse by the next submission.
    frame: CpuStereo,
}

/// Runs a [`UnifiedDetector`] on a worker thread for CPU stereo frames.
pub(crate) struct AsyncDetector {
    job_tx: Option<SyncSender<Job>>,
    result_rx: Receiver<JobResult>,
    handle: Option<JoinHandle<()>>,
    name: &'static str,
    in_flight: bool,
    spare: Option<CpuStereo>,
    worker_gone: bool,
}

impl AsyncDetector {
    /// Move `detector` onto a new worker thread.
    ///
    /// The detector is handed over only after the thread started, so on
    /// failure it is returned to the caller together with the error.
    pub(crate) fn spawn(
        detector: Box<dyn UnifiedDetector>,
    ) -> Result<Self, (std::io::Error, Box<dyn UnifiedDetector>)> {
        let name = detector.name();
        let (det_tx, det_rx) = mpsc::channel::<Box<dyn UnifiedDetector>>();
        let (job_tx, job_rx) = mpsc::sync_channel::<Job>(1);
        let (result_tx, result_rx) = mpsc::sync_channel::<JobResult>(1);
        let spawned = std::thread::Builder::new()
            .name("reco-detect".into())
            .spawn(move || {
                let Ok(mut detector) = det_rx.recv() else {
                    return;
                };
                while let Ok(job) = job_rx.recv() {
                    let detections = detect_stereo(detector.as_mut(), &job);
                    let result = JobResult {
                        detections,
                        frame: job.frame,
                    };
                    if result_tx.send(result).is_err() {
                        break;
                    }
                }
            });
        let handle = match spawned {
            Ok(h) => h,
            Err(e) => return Err((e, detector)),
        };
        if let Err(mpsc::SendError(detector)) = det_tx.send(detector) {
            let _ = handle.join();
            return Err((
                std::io::Error::other("detection worker exited before start"),
                detector,
            ));
        }
        Ok(Self {
            job_tx: Some(job_tx),
            result_rx,
            handle: Some(handle),
            name,
            in_flight: false,
            spare: None,
            worker_gone: false,
        })
    }

    /// Backend name of the wrapped detector.
    pub(crate) fn name(&self) -> &'static str {
        self.name
    }

    /// Whether a job is currently being processed.
    pub(crate) fn busy(&self) -> bool {
        self.in_flight
    }

    /// Collect a finished result, if any. Never blocks.
    pub(crate) fn poll(&mut self) -> Option<Vec<Detection>> {
        if !self.in_flight {
            return None;
        }
        match self.result_rx.try_recv() {
            Ok(result) => {
                self.in_flight = false;
                self.spare = Some(result.frame);
                Some(result.detections)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.in_flight = false;
                self.mark_gone();
                None
            }
        }
    }

    /// Copy `frame` and hand it to the worker. Returns `false` (and does
    /// nothing) if a job is in flight, the frame is not CPU-resident, or
    /// the worker has exited.
    pub(crate) fn submit(&mut self, frame: &StereoFrame, width: u32, height: u32) -> bool {
        if self.in_flight || self.worker_gone {
            return false;
        }
        let Some(copy) = self.copy_frame(frame) else {
            return false;
        };
        let Some(tx) = self.job_tx.as_ref() else {
            return false;
        };
        let job = Job {
            frame: copy,
            width,
            height,
        };
        match tx.try_send(job) {
            Ok(()) => {
                self.in_flight = true;
                true
            }
            Err(TrySendError::Full(job)) => {
                // Cannot happen while in_flight tracks the single slot;
                // keep the buffers and try again next frame.
                self.spare = Some(job.frame);
                false
            }
            Err(TrySendError::Disconnected(_)) => {
                self.mark_gone();
                false
            }
        }
    }

    fn mark_gone(&mut self) {
        if !self.worker_gone {
            log::error!(
                "detector '{}': worker thread exited, detection disabled",
                self.name
            );
            self.worker_gone = true;
        }
    }

    /// Copy the CPU planes of `frame`, reusing the spare buffers when
    /// their layout matches.
    fn copy_frame(&mut self, frame: &StereoFrame) -> Option<CpuStereo> {
        fn fill(dst: &mut Vec<u8>, src: &[u8]) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        let spare = self.spare.take();
        match (frame, spare) {
            (StereoFrame::Nv12(src), Some(CpuStereo::Nv12(mut dst))) => {
                fill(&mut dst.left.y, &src.left.y);
                fill(&mut dst.left.uv, &src.left.uv);
                fill(&mut dst.right.y, &src.right.y);
                fill(&mut dst.right.uv, &src.right.uv);
                Some(CpuStereo::Nv12(dst))
            }
            (StereoFrame::Nv12(src), _) => Some(CpuStereo::Nv12(src.clone())),
            (StereoFrame::Yuv420p(src), Some(CpuStereo::Yuv420p(mut dst))) => {
                fill(&mut dst.left.y, &src.left.y);
                fill(&mut dst.left.u, &src.left.u);
                fill(&mut dst.left.v, &src.left.v);
                fill(&mut dst.right.y, &src.right.y);
                fill(&mut dst.right.u, &src.right.u);
                fill(&mut dst.right.v, &src.right.v);
                Some(CpuStereo::Yuv420p(dst))
            }
            (StereoFrame::Yuv420p(src), _) => Some(CpuStereo::Yuv420p(src.clone())),
            (_, spare) => {
                self.spare = spare;
                None
            }
        }
    }
}

impl Drop for AsyncDetector {
    fn drop(&mut self) {
        // Closing the job channel ends the worker loop after the current job.
        self.job_tx = None;
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            log::error!("detector '{}': worker thread panicked", self.name);
        }
    }
}

/// Run `detector` on both cameras of a job (worker side).
fn detect_stereo(detector: &mut dyn UnifiedDetector, job: &Job) -> Vec<Detection> {
    let (left, right) = match &job.frame {
        CpuStereo::Nv12(p) => (
            RawFrame {
                y: &p.left.y,
                chroma: ChromaFormat::Nv12 { uv: &p.left.uv },
                width: job.width,
                height: job.height,
            },
            RawFrame {
                y: &p.right.y,
                chroma: ChromaFormat::Nv12 { uv: &p.right.uv },
                width: job.width,
                height: job.height,
            },
        ),
        CpuStereo::Yuv420p(p) => (
            RawFrame {
                y: &p.left.y,
                chroma: ChromaFormat::Yuv420p {
                    u: &p.left.u,
                    v: &p.left.v,
                },
                width: job.width,
                height: job.height,
            },
            RawFrame {
                y: &p.right.y,
                chroma: ChromaFormat::Yuv420p {
                    u: &p.right.u,
                    v: &p.right.v,
                },
                width: job.width,
                height: job.height,
            },
        ),
    };
    let mut detections = Vec::new();
    for (camera, raw) in [(CameraId::Left, left), (CameraId::Right, right)] {
        match detector.detect(camera, &DetectorFrame::Cpu(raw)) {
            Ok(v) => detections.extend(v),
            Err(e) => log::warn!("detector '{}' {camera:?}: {e}", detector.name()),
        }
    }
    detections
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::detector::DetectorError;
    use crate::source::Nv12Data;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// Sleeps per call and reports the first luma byte as `class_id`,
    /// so tests can tell which frame a result belongs to.
    struct SlowDetector {
        delay: Duration,
        calls: Arc<AtomicUsize>,
    }

    impl UnifiedDetector for SlowDetector {
        fn name(&self) -> &'static str {
            "slow-mock"
        }

        fn detect(
            &mut self,
            camera: CameraId,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            std::thread::sleep(self.delay);
            self.calls.fetch_add(1, Ordering::Relaxed);
            let DetectorFrame::Cpu(raw) = frame else {
                return Err(DetectorError::UnsupportedFrameKind);
            };
            Ok(vec![Detection {
                camera,
                class_id: u16::from(raw.y[0]),
                confidence: 0.9,
                center_x: 0.5,
                center_y: 0.5,
                width: 0.1,
                height: 0.1,
            }])
        }
    }

    fn nv12(marker: u8) -> StereoFrame {
        let plane = |v| Nv12Data {
            y: vec![v; 16],
            uv: vec![128; 8],
        };
        StereoFrame::Nv12(Nv12FramePair {
            left: plane(marker),
            right: plane(marker),
        })
    }

    fn wait(det: &mut AsyncDetector) -> Vec<Detection> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(d) = det.poll() {
                return d;
            }
            assert!(Instant::now() < deadline, "no result within 5 s");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn spawn(delay_ms: u64) -> (AsyncDetector, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let det = AsyncDetector::spawn(Box::new(SlowDetector {
            delay: Duration::from_millis(delay_ms),
            calls: Arc::clone(&calls),
        }))
        .unwrap_or_else(|(e, _)| panic!("spawn failed: {e}"));
        (det, calls)
    }

    #[test]
    fn submit_returns_immediately_and_result_arrives_later() {
        let (mut det, calls) = spawn(50);
        let t0 = Instant::now();
        assert!(det.submit(&nv12(7), 4, 4));
        assert!(t0.elapsed() < Duration::from_millis(40), "submit blocked");
        assert!(det.busy());
        let d = wait(&mut det);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].camera, CameraId::Left);
        assert_eq!(d[1].camera, CameraId::Right);
        assert!(d.iter().all(|x| x.class_id == 7));
        assert!(!det.busy());
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn second_submit_is_rejected_while_busy() {
        let (mut det, calls) = spawn(50);
        assert!(det.submit(&nv12(1), 4, 4));
        assert!(!det.submit(&nv12(2), 4, 4));
        let d = wait(&mut det);
        assert!(d.iter().all(|x| x.class_id == 1));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn buffers_are_reused_with_new_content() {
        let (mut det, _) = spawn(1);
        assert!(det.submit(&nv12(3), 4, 4));
        assert!(wait(&mut det).iter().all(|x| x.class_id == 3));
        assert!(det.spare.is_some());
        assert!(det.submit(&nv12(9), 4, 4));
        assert!(wait(&mut det).iter().all(|x| x.class_id == 9));
    }

    #[test]
    fn gpu_frames_are_not_submitted() {
        let (mut det, calls) = spawn(1);
        let gpu = StereoFrame::GpuResident {
            left_slot: 0,
            right_slot: 1,
        };
        assert!(!det.submit(&gpu, 4, 4));
        assert!(!det.busy());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn drop_joins_worker_with_job_in_flight() {
        let (mut det, calls) = spawn(30);
        assert!(det.submit(&nv12(5), 4, 4));
        drop(det);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
