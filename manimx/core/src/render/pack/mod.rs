//! Pack: the scenes the renderer is sent (`Update`s, world/) turned into
//! the records the GPU reads (`Packer`, packer.rs), through the store it
//! keeps of each scene (store.rs). Nothing here touches the GPU.

pub mod arena;
pub mod bvh;
pub mod color;
pub mod lights;
pub mod meshes;
pub mod packer;
pub mod records;
pub mod shadows;
pub mod shapes;
pub mod store;
pub mod vectors;
