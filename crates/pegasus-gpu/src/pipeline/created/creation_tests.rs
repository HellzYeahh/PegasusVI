//! Creations through the real creation path, saved through the real save:
//! the queue shares the registered shaders' bytes, a warm run writes
//! nothing, and two threads naming one shader store it once.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::frames::{buffered, frames};
use super::saving::save_queue;
use super::startup::each_record;
use super::{
    DRAWN_LIST_FILE, PSO_LIST_FILE, QUAD_LIST_FILE, QUEUE, SHADER_STORE_FILE, SHADER_STORE_MAGIC,
    save,
};
use crate::object::S_OK as HR_OK;
use crate::pipeline::{
    Bytecode, ComputeHead, GraphicsHead, PIPELINE_IIDS, Shader, create_compute, create_graphics,
    pipeline, release,
};

const CONTAINERS: usize = 128;
const CONTAINER_BYTES: usize = 256 << 10;

/// A folder under the target folder for one test, emptied of the list's
/// files and removed when dropped.
pub(super) struct TestFolder {
    root: PathBuf,
}

impl TestFolder {
    pub(super) fn make() -> TestFolder {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let name = format!("shader-catalog-test-{}-{nanos}", std::process::id());
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join(name);
        std::fs::create_dir_all(&root).unwrap();
        TestFolder { root }
    }

    pub(super) fn path(&self) -> &Path {
        &self.root
    }

    /// The file `name` in the folder.
    pub(super) fn file(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
}

impl Drop for TestFolder {
    fn drop(&mut self) {
        for name in [
            PSO_LIST_FILE,
            SHADER_STORE_FILE,
            QUAD_LIST_FILE,
            DRAWN_LIST_FILE,
        ] {
            std::fs::remove_file(self.file(name)).ok();
        }
        std::fs::remove_dir(&self.root).ok();
    }
}

fn code(bytes: &[u8]) -> Bytecode {
    Bytecode {
        code: bytes.as_ptr(),
        size: bytes.len(),
    }
}

/// Creates a compute pipeline of `container` the way the title does; its
/// shader.
fn create_compute_of(container: &[u8]) -> Arc<Shader> {
    let head = ComputeHead {
        root: std::ptr::null(),
        stage: code(container),
    };
    let mut made = std::ptr::null();
    assert_eq!(
        create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut made),
        HR_OK
    );
    assert!(!made.is_null());
    let shader = Arc::clone(&pipeline(made).shaders[0]);
    assert_eq!(release(made), 0);
    assert!(
        shader.console_code.as_slice() == container,
        "the registered bytes differ from the input"
    );
    shader
}

/// Creates a vertex and pixel pipeline; its shaders.
fn create_graphics_of(vertex: &[u8], pixel: &[u8]) -> Vec<Arc<Shader>> {
    let head = GraphicsHead {
        root: std::ptr::null(),
        stages: [vertex, pixel, &[], &[], &[]].map(code),
    };
    let mut made = std::ptr::null();
    assert_eq!(
        create_graphics(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut made),
        HR_OK
    );
    assert!(!made.is_null());
    let shaders = pipeline(made).shaders.clone();
    assert_eq!(release(made), 0);
    shaders
}

/// [`CONTAINERS`] compute creations, each container told apart by its
/// first four bytes.
fn create_many() -> Vec<Arc<Shader>> {
    (0..CONTAINERS as u32)
        .map(|n| {
            let mut container = vec![0u8; CONTAINER_BYTES];
            container[..4].copy_from_slice(&n.to_le_bytes());
            create_compute_of(&container)
        })
        .collect()
}

/// The shaders each record of a list file names, in file order.
fn shaders_of_records(list: &[u8]) -> Vec<Vec<(&'static str, u64)>> {
    let mut all = Vec::new();
    each_record(list, |body| all.push(body.stage_refs().collect()));
    all
}

/// The stage and short value of each shader of `shaders`.
fn named(shaders: &[Arc<Shader>]) -> Vec<(&'static str, u64)> {
    shaders
        .iter()
        .map(|s| (s.stage, u64::from_str_radix(&s.hash, 16).unwrap()))
        .collect()
}

#[test]
fn queued_shaders_share_their_bytes_and_a_warm_save_writes_nothing() {
    let scratch = TestFolder::make();
    super::super::blobs::use_pipeline_cache(scratch.path().to_path_buf());
    let live = create_many();
    let bytes_copied = {
        let queue = QUEUE.lock().unwrap();
        let containers = &queue.as_ref().unwrap().containers.items;
        assert_eq!(containers.len(), CONTAINERS);
        let mut copied = 0usize;
        for (queued, made) in containers.iter().zip(&live) {
            if !Arc::ptr_eq(queued, made) {
                copied += queued.console_code.len();
            }
        }
        copied
    };
    println!("queued shader bytes: {bytes_copied} copied for {CONTAINERS} containers");
    assert_eq!(
        bytes_copied, 0,
        "the queue shares the registered shaders' bytes"
    );

    let buffer = buffered(std::io::sink()).capacity();
    assert!(buffer <= 1 << 20);
    assert_eq!(save().unwrap().unwrap(), (CONTAINERS, CONTAINERS));
    let store_path = scratch.file(SHADER_STORE_FILE);
    let list_path = scratch.file(PSO_LIST_FILE);
    let mut index = None;
    {
        let store = std::fs::read(&store_path).unwrap();
        let list = std::fs::read(&list_path).unwrap();
        let mut end = 0;
        let mut stored = 0;
        for (container, container_end) in frames(&store, SHADER_STORE_MAGIC).unwrap() {
            let made = &live[stored];
            assert_eq!(blake3::hash(container).to_hex()[..16], *made.hash);
            assert!(
                container == made.console_code.as_slice(),
                "stored container {stored} differs from the input"
            );
            stored += 1;
            end = container_end;
        }
        assert_eq!((end, stored), (store.len(), CONTAINERS));
        let records = shaders_of_records(&list);
        let list_end = super::startup::each_record(&list, |_| {});
        assert_eq!(list_end, list.len() as u64);
        assert_eq!(records.len(), CONTAINERS);
        for (shaders, made) in records.iter().zip(&live) {
            assert_eq!(
                shaders,
                &[("compute", u64::from_str_radix(&made.hash, 16).unwrap())]
            );
        }
        let payload = CONTAINERS * CONTAINER_BYTES;
        println!(
            "cold catalog: {stored} containers and {} records, {payload} payload bytes, {} bytes besides on disk, {buffer} bytes of writer buffer",
            records.len(),
            store.len() - payload + list.len()
        );

        // The next process: nothing noted, nothing indexed.
        *QUEUE.lock().unwrap() = None;
        let _ = create_many();
        let warm = save_queue(scratch.path(), &mut index, &QUEUE, |_, _, _| {
            panic!("a warm save opened the store to append")
        });
        assert_eq!(warm.unwrap().unwrap(), (0, CONTAINERS));
        assert!(
            std::fs::read(&store_path).unwrap() == store,
            "a warm save changed the store"
        );
        assert!(
            std::fs::read(&list_path).unwrap() == list,
            "a warm save changed the list"
        );
        println!("warm catalog: no new containers or records, both files unchanged");
    }

    let both_ready = std::sync::Barrier::new(2);
    let [one, two] = std::thread::scope(|scope| {
        let create = |pixel: &'static [u8]| {
            let both_ready = &both_ready;
            scope.spawn(move || -> Vec<Arc<Shader>> {
                // Both threads create at once.
                both_ready.wait();
                create_graphics_of(b"shader catalog shared vertex", pixel)
            })
        };
        let threads = [
            create(b"shader catalog first pixel"),
            create(b"shader catalog second pixel"),
        ];
        threads.map(|thread| thread.join().unwrap())
    });
    assert!(Arc::ptr_eq(&one[0], &two[0]));
    assert_ne!(one[1].hash, two[1].hash);
    assert_eq!(
        save_queue(
            scratch.path(),
            &mut index,
            &QUEUE,
            super::saving::append_containers
        )
        .unwrap()
        .unwrap(),
        (2, CONTAINERS + 2)
    );
    let store = std::fs::read(store_path).unwrap();
    let mut times: HashMap<String, usize> = HashMap::new();
    let mut end = 0;
    for (container, container_end) in frames(&store, SHADER_STORE_MAGIC).unwrap() {
        *times
            .entry(blake3::hash(container).to_hex()[..16].to_owned())
            .or_default() += 1;
        end = container_end;
    }
    assert_eq!(end, store.len());
    assert_eq!(times.len(), CONTAINERS + 3);
    assert!(times.values().all(|&n| n == 1));
    for shader in [&one[0], &one[1], &two[1]] {
        assert_eq!(times.get(&shader.hash), Some(&1));
    }
    let list = std::fs::read(list_path).unwrap();
    let records = shaders_of_records(&list);
    for shaders in [&one, &two] {
        let wanted = named(shaders);
        assert_eq!(
            records.iter().filter(|shaders| **shaders == wanted).count(),
            1
        );
    }
    println!("two threads, one shared container: two records, the container stored once");
}
