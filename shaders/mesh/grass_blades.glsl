// One blade as mesh/grass_grow.comp leaves it for the two passes that draw it, in 36 bytes.
struct Grown {
    float x, y, z; // Its root.
    uint lean;     // Two half floats.
    uint leant;    // One frame ago.
    uint size;     // Height and width, half floats.
    uint stance;   // The ground's normal, ten bits each of x and z; which way the blade is turned, eleven; a leaf, one.
    uint foot;     // Colours, as roots: eleven, eleven and ten bits.
    uint tip;
};
struct Draw { uint indexCount, instanceCount, firstIndex; int vertexOffset; uint firstInstance; };
const uint grassBatch = 256u;   // Blades to an instance: src/render/frame/grass.cpp makes the indices for as many.
