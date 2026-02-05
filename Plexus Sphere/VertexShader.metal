#include <metal_stdlib>
using namespace metal;

// --- CONSTANTS & CONFIGURATION ---

// Simulation Settings
constant float CONNECTION_DISTANCE  = 0.40;
constant float MIN_LINE_VISIBILITY  = 0.001; // Cutoff to prevent invisible lines taking memory
constant uint  MAX_SAFE_LINE_INDEX  = 149998; // Max buffer size (150,000) minus 2 vertices

// Line Visuals
constant float LINE_BRIGHTNESS_BOOST = 10.0;
constant float LINE_DEPTH_FADE_START = -5.5; // Furthest Z (starts fading here)
constant float LINE_DEPTH_FADE_END   = -3.5; // Closest Z (fully solid here)
constant float LINE_BACK_OPACITY     = 0.1;  // Minimum opacity for lines in the back

// Dot Visuals
constant float DOT_SIZE              = 10.0;
constant float DOT_DEPTH_FADE_START  = -5.5;
constant float DOT_DEPTH_FADE_END    = -3.5;
constant float DOT_BACK_OPACITY      = 0.15; // Minimum opacity for dots in the back

// Dot Shape (Fragment Shader)
constant float DOT_RADIUS            = 0.5;  // UV Space radius (0.0 to 0.5)
constant float DOT_SMOOTH_START      = 0.4;  // Start softening edge
constant float DOT_SMOOTH_END        = 0.5;  // End softening edge

/*
 In GPU programming, a "Tile" is a small chunk of data that we load into Threadgroup Memory (L1 Cache).
 This memory is extremely fast—much faster than the main Global Memory (RAM).

 Here is the analogy to understand why we do this:
 
    The "Library" Analogy
    
 Imagine you have 1,000 students (Particles) in a library.
 Each student needs to check if they are friends with any of the other 999 students.
    
    1. The Slow Way (Global Memory)
 
        Process: Student #1 stands up, walks to the main bookshelf (RAM), finds the book for Student #2, checks it, puts it back. Then walks back to the shelf for Student #3, and so on.
 
        Result: Student #1 has to make 999 trips to the bookshelf. Since there are 1,000 students, that is 1,000,000 trips total. The hallway is jammed. This is your original code.
 
    2. The Tiled Way (Threadgroup Memory)
    
        Process:
 
            - The teacher says, "Okay, everyone, grab the first 256 books (The Tile) and put them on this table in the middle of the room (Threadgroup Memory)."
  
            - Now, Student #1 sits at the table and quickly checks those 256 books without walking anywhere.
  
            - Once everyone is done with those books, the teacher says, "Okay, swap them for the next 256 books."
 
        Result: Instead of making millions of trips, the group only makes a few trips to load the table.
 
 In Your Code
 
    1. Global Memory (Slow): device Particle *particles
 
        This lives in the main GPU RAM. It is huge but slow to access repeatedly.
 
    2. Threadgroup Memory (Fast): threadgroup float3 sharedPositions[BLOCK_SIZE]
 
        This is a tiny, temporary memory space that is exclusively shared by the 256 threads running together. It is nearly instant to read.
 
 The Algorithm Step-by-Step
 
    1. Load: The 256 threads work together. Each thread grabs one particle from Global Memory and puts it into the fast Threadgroup array.
 
    2. Wait (threadgroup_barrier): We must wait until all 256 threads have finished loading their piece of data.
 
    3. Process: Now that the data is in the fast memory (the "Tile"), every thread loops through it 256 times to do the distance check. This is blazing fast.
    
    4. Repeat: Move to the next "Tile" (the next chunk of 256 particles).
 
 By doing this, you reduced the number of times the GPU has to reach out to slow RAM by a factor of 256.
 
 ------------------------------------------------------------------------
 
 Here is a comprehensive analogy that breaks down Tiling, Threadgroup Memory, and Cooperative Loading using a scenario everyone understands: Cooking in a Professional Kitchen.
 
 The Scenario
 
 Imagine you are a Chef (a Thread) in a massive kitchen. You are holding a specific ingredient, let's say a Strawberry (Your Particle).
 
 Your job is to check if your Strawberry tastes good combined with every other ingredient in the restaurant (1,000 other ingredients).
 
    1. The Slow Way (Global Memory)
 
        The Setup: All 1,000 ingredients are stored in a huge Walk-in Freezer (Global Memory) located in the basement.
    
    The Process:
        
        1. You stay at your station.
        2. You run down to the basement.
        3. You grab ingredient #1 (e.g., Chocolate).
        4. You run back up to your station to taste-test it with your Strawberry.
        5. ou run back down to the basement.
        6. You grab ingredient #2 (e.g., Garlic).
        7. You run back up...
 
    The Result: You spend 99% of your time running up and down the stairs. The actual "cooking" (math) takes almost no time, but the "travel" (memory access) is killing you.
 
    2. The Tiled Way (Threadgroup Memory)
 
        The Setup: You are now working with a team of 256 Chefs. You have a large Prep Table (Threadgroup Memory) right in the middle of the kitchen. It is small (can only hold 256 items), but it is within arm's reach.
 
    The Process (Tiling):
 
        Instead of running to the basement for every single item, the Head Chef says: "We are going to bring up the ingredients in batches (Tiles)."
 
    Step A: Cooperative Loading (The Teamwork)
 
        The 256 chefs don't wait for one person to bring up a box.
            
            - The Command: "Everyone, run to the basement and grab ONE item each."
            - The Action: All 256 chefs run down, grab one unique ingredient, run back, and place it on the Prep Table.
            - The Result: In just one trip, the Prep Table is instantly full of 256 different ingredients.
 
         
         +-------------------------------------------------------------+
         | // Each thread (chef) loads ONE item into shared memory     |
         | // (table)                                                  |
         |                                                             |
         |     sharedPositions[localId] = particles[idx].position;     |
         +-------------------------------------------------------------+
 
    Step B: The Barrier (The Whistle)
 
        You can't start cooking until the table is full, or you might miss an ingredient.
 
        The Action: The Head Chef blows a whistle. "Nobody touch the table until the last chef puts their item down!"
 
         +-------------------------------------------------------------+
         | // Synchronize all chefs before serving from the table      |
         |                                                             |
         |   threadgroup_barrier(mem_flags::mem_threadgroup);          |
         +-------------------------------------------------------------+
 
    Step C: Processing the Tile (The Fast Part)
 
        Now, the Prep Table is full of 256 ingredients.
 
        The Action: You (holding your Strawberry) stand at the table.
                    You quickly go down the line and test your Strawberry against the 256 items sitting right there in front of you.
 
        The Speed: Because the items are on the table (L1 Cache), you don't have to run to the basement.           You just move your hand. It's instant.

    Step D: Next Tile
        
        Once everyone has finished testing against those 256 items:
 
        The Action: "Okay, clear the table! Everyone run down and grab the next batch of 256 ingredients."
 
    Repeat until all 1,000 ingredients have been tested.
*/
#define BLOCK_SIZE 256

// --- DATA STRUCTURES ---
struct Particle {
    float3 position;
    float3 velocity;
    float padding;
};

struct Uniforms {
    float4x4 modelMatrix;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
};

struct PlexusParams {
    float4 linesColor;
    float4 particlesColor;
    float particlesSpeed;
};

struct VertexOut {
    float4 position [[position]];
    float pointSize [[point_size]];
    float4 color;
    float isDot;
};

// --- COMPUTE KERNEL: Optimized Plexus Simulation ---
// A high-performance GPGPU function responsible for updating particle positions
// and procedurally generating connection geometry.
// 1. Thread Parallelism:
//    - This function executes thousands of times simultaneously on the GPU.
//    - Each 'thread' represents a single worker handling one specific particle.
// 2. The Parameter Breakdown:
//    - `particles [[buffer(0)]]`: The primary persistent storage for particle State (Position/Velocity).
//    - `lineVertices [[buffer(1)]]`: A massive output buffer where we write the XYZ positions and Alpha
//      transparency for every connecting line segment generated this frame.
//    - `vertexCount [[buffer(2)]]`: A thread-safe global counter. Threads use atomic operations to
//      reserve their own "slot" in the lineVertices buffer without overwriting each other.
//    - `particleCount [[buffer(3)]]`: Tells the shader exactly how many items are in the array so
//      padding threads don't read past the end of memory.
//    - `params [[buffer(4)]]`: The "Remote Control" from Swift. Contains the dynamic colors and
//      speeds you change via SwiftUI sliders.
//    - `id [[thread_position_in_grid]]`: The global index of the particle this specific thread is
//      responsible for (0 to 799).
//    - `localId [[thread_position_in_threadgroup]]`: The index within a small team (Tile). Used to
//      cooperatively load data into ultra-fast L1 cache memory.
kernel void plexus_compute_optimized(device Particle *particles [[buffer(0)]],
                                     device float4 *lineVertices [[buffer(1)]],
                                     device atomic_uint &vertexCount [[buffer(2)]],
                                     constant uint &particleCount [[buffer(3)]],
                                     constant PlexusParams &params [[buffer(4)]],
                                     uint id [[thread_position_in_grid]],
                                     uint localId [[thread_position_in_threadgroup]]) {
    
    // --- The Boundary Guard (Ghost Thread Safety) ---
    // Prevents "Padding Threads" from accessing memory that doesn't exist.
    // 1. Why this is necessary:
    //    - As we calculated in Swift, the GPU launches threads in fixed blocks of 256.
    //    - If you have 800 particles, the GPU actually launches 1024 threads (the smallest multiple of 256).
    //    - Threads with IDs 800 through 1023 are "Ghost Threads"—they have no data to process.
    // 2. Preventing Memory Corruption:
    //    - Without this line, a ghost thread would try to read `particles[1000]`.
    //    - This is "Out-of-Bounds" memory access, which leads to unpredictable glitches,
    //      corrupted pixels, or an instant GPU driver crash.
    // 3. Early Exit:
    //    - `return` tells the GPU core to stop executing for this specific thread ID immediately.
    //    - This keeps the math restricted strictly to your 800 valid particles.
    if (id >= particleCount) return;
    
    // --- Global Memory Read: Position ---
    // Fetches the current 3D coordinates for the particle associated with this thread.
    // 1. Array Indexing:
    //    - Uses the unique thread ID to calculate the memory offset within the 'particles' buffer.
    //    - Accesses the 'position' member of the Particle struct directly from the GPU's VRAM.
    // 2. Data Alignment:
    //    - The GPU reads a 'float3' (12 bytes).
    //    - Because the 'Particle' struct in Swift was padded to match Metal's 16-byte alignment
    //      requirements, this read operation is hardware-optimized for speed.
    // 3. Thread-Local Storage:
    //    - The value is copied from Global Memory into a fast, thread-local register named 'pos'.
    //    - This register holds the coordinate value during the execution of the rotation math
    //      that follows in the kernel.
    float3 pos = particles[id].position;
    
    // --- Global Memory Read: Velocity ---
    // Accesses the drift vector data for the particle associated with this thread index.
    // 1. Memory Coalescing:
    //    - Because this read immediately follows the 'position' read, the GPU hardware
    //      can group these requests into a single transaction.
    //    - Accessing 'position' and 'velocity' in succession utilizes the data already
    //      brought into the L1 cache, minimizing latency.
    // 2. Vector Type:
    //    - The data is loaded as a 'float3' into a hardware register.
    //    - This local copy allows for high-speed manipulation during the speed scaling
    //      and normalization steps without further accessing the VRAM.
    // 3. Mathematical Significance:
    //    - This vector serves as the input for both the movement magnitude (speed)
    //      and the directional axis of rotation.
    //    - Its persistent state in memory ensures that particles maintain a consistent
    //      trajectory across frames until mathematically modified.
    float3 vel = particles[id].velocity;
    
    // --- Speed Scaling (Magnitude Calculation) ---
    // Calculates the frame-specific movement distance using the dynamic particles speed.
    // 1. Vector Magnitude:
    //    - The length(vel) function computes the L2 norm (Euclidean length) of the drift vector.
    //    - This retrieves the base scalar speed value assigned to the particle during setup.
    // 2. Uniform Buffer Integration:
    //    - The base speed is multiplied by params.particlesSpeed, a float value passed
    //      from the SwiftUI interface via buffer slot 4.
    //    - This allows the CPU to dynamically scale the GPU's physics simulation
    //      intensity in real-time without re-allocating memory.
    // 3. Mathematical Result:
    //    - The 'speed' variable represents the displacement factor that will be
    //      applied to the rotation formula.
    //    - Higher values result in larger positional shifts per frame, visually
    //      appearing as faster particle drift.
    float speed = length(vel) * params.particlesSpeed;
    
    // --- Vector Normalization (Unit Axis Derivation) ---
    // Calculates a unit vector that represents the pure direction of the particle's movement.
    // 1. Direction Extraction:
    //    - The normalize() function divides the velocity vector by its own length.
    //    - This removes the magnitude (speed) information from the vector while preserving its
    //      exact orientation in 3D space.
    // 2. Unit Vector Property:
    //    - The resulting 'axis' vector is mathematically guaranteed to have a length of exactly 1.0.
    //    - This is a strict requirement for the Rodrigues' Rotation Formula used later in the kernel;
    //      using a non-normalized axis would result in scaling errors or geometric distortion of the sphere.
    // 3. Mathematical Utility:
    //    - In the subsequent physics update, this unit vector serves as the fixed axle around
    //      which the particle's position will be mathematically rotated.
    float3 axis = normalize(vel);
    
    // --- Pre-calculation: Cosine of Displacement ---
    // Computes the cosine component of the rotation angle for the current frame.
    // 1. Trigonometric Operation:
    //    - The cos() function calculates the cosine of the 'speed' variable.
    //    - In the context of the rotation formula, this represents the scalar
    //      projection of the position vector that remains parallel to the
    //      original axes.
    // 2. Hardware Instruction:
    //    - This executes as a high-performance native math instruction on
    //      the GPU's Special Function Unit (SFU).
    //    - Since cosine is used multiple times in the Rodrigues' Rotation
    //      Formula, pre-calculating it into a thread-local variable ('cos_t')
    //      reduces redundant clock cycles.
    // 3. Positional Influence:
    //    - If speed is zero (no movement), cos(0) equals 1.0, which mathematically
    //      ensures the particle's position remains unchanged during the update.
    float cos_t = cos(speed);
    
    // --- Pre-calculation: Sine of Displacement ---
    // Computes the sine component of the rotation angle for the current frame.
    // 1. Trigonometric Operation:
    //    - The sin() function calculates the sine of the 'speed' variable.
    //    - In the Rodrigues' Rotation Formula, this scalar determines the
    //      magnitude of the component perpendicular to both the rotation
    //      axis and the current position vector.
    // 2. Cross-Product Interaction:
    //    - This value will be multiplied by the result of the cross product
    //      between the axis and the position.
    //    - This interaction is mathematically responsible for the actual
    //      "twist" or orbital displacement of the particle around its axis.
    // 3. Hardware Optimization:
    //    - Executed on the GPU's Special Function Unit (SFU) for near-instant
    //      precision.
    //    - Storing this in 'sin_t' prevents the kernel from re-calculating
    //      the same sine value during the multi-step vector operation below.
    float sin_t = sin(speed);
    
    // --- Rodrigues' Rotation Formula Implementation ---
    // Mathematically rotates the position vector around the unit axis by the calculated angle.
    // 1. Vector Scaling (Component 1): `pos * cos_t`
    //    - Scales the original position vector by the cosine of the angle.
    //    - This preserves the portion of the position that remains static relative to the rotation.
    // 2. Cross Product Interaction (Component 2): `cross(axis, pos) * sin_t`
    //    - Calculates a vector perpendicular to both the rotation axis and the current position.
    //    - Multiplying by the sine of the angle creates the circular tangential displacement.
    // 3. Dot Product Projection (Component 3): `(axis * dot(axis, pos)) * (1.0 - cos_t)`
    //    - The dot product `dot(axis, pos)` finds the projection of the position onto the axis.
    //    - This term ensures the rotation is restricted to the plane perpendicular to the axis,
    //      maintaining the particle's distance from the center of rotation.
    // 4. Final Integration:
    //    - Summing these three components results in the new 3D coordinate for the particle.
    //    - This is more computationally efficient for rotating a single point than
    //      constructing a full 4x4 rotation matrix.
    pos = (pos * cos_t) + (cross(axis, pos) * sin_t) + (axis * dot(axis, pos)) * (1.0 - cos_t);

    // --- Global Memory Write: Updated Position ---
    // Commits the newly calculated 3D coordinates back to the persistent storage.
    // 1. VRAM Write Operation:
    //    - Transfers the data from the thread's local hardware register ('pos') back to the 'particles' buffer in global memory.
    //    - This update ensures that the next frame's simulation begins from this new position, creating continuous movement.
    // 2. Memory Coherency:
    //    - By writing to the specific 'position' member of the struct using the unique 'id', each thread updates its own dedicated memory slot.
    //    - This prevents race conditions between parallel threads, as no two threads write to the same memory address.
    // 3. Pipeline Completion:
    //    - This is the final step of the physics simulation for this particle.
    //    - Once this write is committed, the data is available for the Render Encoder to read and draw the particle on the screen.
    particles[id].position = pos;
    
    // --- Threadgroup Memory Allocation (Tile-Based Caching) ---
    // Reserves a block of high-speed, on-chip memory shared by all threads within a single threadgroup.
    // 1. Memory Tier:
    //    - Unlike the 'particles' buffer (Global Memory), 'sharedPositions' is located in the Threadgroup (Local) memory.
    //    - This memory tier is physically closer to the GPU cores, offering significantly lower latency and higher bandwidth than VRAM.
    // 2. Cooperative Loading:
    //    - All 256 threads in the group (defined by BLOCK_SIZE) will work together to load one "tile" of particle data into this space.
    //    - This allows each thread to read neighbor data from this fast cache during distance checks, rather than making thousands of redundant trips to Global Memory.
    // 3. Array Structure:
    //    - The array stores only the `float3` position data, as velocity and parameters are not needed for the proximity detection phase.
    //    - The size of this array must match the `threadsPerThreadgroup` value defined in the Swift code to ensure every thread has a corresponding slot.
    threadgroup float3 sharedPositions[BLOCK_SIZE];
    
    // --- Pre-calculation: Squared Connection Threshold ---
    // Computes the squared distance limit for particle-to-particle connectivity.
    // 1. Optimization Strategy (Avoiding Square Roots):
    //    - Calculating the Euclidean distance between two points requires a square root operation ($d = \sqrt{x^2 + y^2 + z^2}$), which is computationally expensive on the GPU.
    //    - By squaring the threshold constant (`CONNECTION_DISTANCE`) once, the kernel can later compare it directly against the squared distance ($d^2 = x^2 + y^2 + z^2$).
    //    - This mathematical shortcut eliminates the need for the square root instruction during the intensive distance-checking loops.
    // 2. Hardware Efficiency:
    //    - This value is stored in a thread-local register.
    //    - During the proximity checks, the GPU performs a simple dot product and a comparison against this 'connectRangeSq' value, significantly reducing clock cycles per thread.
    // 3. Constant Integration:
    //    - The `CONNECTION_DISTANCE` value is a pre-processor macro or constant defined in the Metal header.
    //    - Squaring it here ensures the threshold is ready for use in the tile-based comparison logic.
    float connectRangeSq = CONNECTION_DISTANCE * CONNECTION_DISTANCE;

    // --- Outer Loop: Tile-Based Iteration ---
    // Initiates the high-level loop to compare the current particle against all other particles in the system.
    // 1. Complexity Management:
    //    - A naive distance check for 800 particles requires 640,000 checks (N²).
    //    - This loop breaks the global particle list into "Tiles" of a fixed size (defined by BLOCK_SIZE, e.g., 256).
    //    - By iterating tile-by-tile instead of particle-by-particle, the kernel can perform cooperative memory loads.
    // 2. Loop Increment: `tile += BLOCK_SIZE`
    //    - The loop jumps by the threadgroup size each iteration.
    //    - In each pass, the threadgroup loads exactly one block of particle positions into the fast `sharedPositions` cache.
    // 3. Hardware Alignment:
    //    - The loop terminates when it has covered the total `particleCount`.
    //    - This structure ensures that even if the total count is large, the GPU's memory bandwidth is utilized efficiently by reading contiguous chunks of data.
    for (uint tile = 0; tile < particleCount; tile += BLOCK_SIZE) {
        
        // --- Global Index Calculation (Tile-Relative Mapping) ---
        // Derives the specific index in the global particles buffer that this thread is responsible for loading.
        // 1. The Offset Math:
        //    - 'tile' represents the starting index of the current block of 256 particles being processed.
        //    - 'localId' represents the unique ID of the thread within its team (0 to 255).
        //    - Adding them together calculates the exact position in the global array from which this thread will pull data.
        // 2. Cooperative Mapping:
        //    - This ensures that every thread in the group is mapped to a unique particle in the global VRAM.
        //    - When the group executes the load command, 256 unique particles are read in parallel and moved into the shared memory "cache."
        // 3. Efficiency:
        //    - By using this calculation, the threadgroup performs a "coalesced" read, which is the most efficient way to utilize the GPU's memory bandwidth.
        uint idx = tile + localId;

        // --- Tile Boundary Validation ---
        // Verifies that the calculated global index is within the valid range of the particle array.
        // 1. Array Bounds Protection:
        //    - Since the total 'particleCount' may not be a perfect multiple of 'BLOCK_SIZE', the final tile
        //      in the loop may contain indices that extend beyond the actual data.
        //    - This conditional prevents threads from attempting to read memory addresses outside
        //      the allocated 'particles' buffer, which would cause a GPU memory access violation.
        // 2. Hardware Instruction Masking:
        //    - For threads where 'idx' is out of bounds, the GPU hardware masks (disables) the execution
        //      of the memory load within the 'if' block.
        //    - This ensures that only threads mapped to real particles participate in the cooperative
        //      data transfer to shared memory.
        // 3. Logic Preservation:
        //    - This check is the companion to the 'else' logic (implied or explicit), where out-of-bounds
        //      slots in the 'sharedPositions' array are typically filled with a sentinel value
        //      (like infinity) to prevent ghost particles from forming connections.
        if (idx < particleCount) {
            // --- Data Migration: Global to Shared Memory ---
            // Transfers a single particle position from the VRAM buffer to the on-chip threadgroup cache.
            // 1. Cooperative Load Execution:
            //    - Each thread in the threadgroup performs a parallel read from a unique index in global memory.
            //    - The results are written into the 'sharedPositions' array at the slot corresponding to the thread's 'localId'.
            // 2. Bandwidth Efficiency:
            //    - By moving data from the high-latency 'particles' buffer into the low-latency 'sharedPositions' array, the kernel reduces the total number of global memory transactions.
            //    - Once this load is complete, every thread in the group can access these 256 positions internally without re-accessing the main VRAM.
            // 3. Thread-Level Responsibility:
            //    - No thread writes to another thread's 'localId' slot, ensuring a race-free population of the shared memory tile.
            sharedPositions[localId] = particles[idx].position;
        }
        
        // --- Synchronization Barrier (Execution & Memory Fence) ---
        // Forces all threads within the threadgroup to wait until the entire team reaches this point.
        // 1. Thread Synchronization:
        //    - Threads in a GPU run at different speeds. Without this barrier, one thread might start
        //      calculating distances before another thread has finished loading its assigned particle
        //      position into `sharedPositions`.
        //    - This command acts as a "Gate": no thread can proceed to the next line of code until all
        //      256 threads in the group have arrived.
        // 2. Memory Visibility (`mem_threadgroup`):
        //    - This flag ensures that all writes to the `sharedPositions` array are physically committed
        //      and visible to every other thread in the group.
        //    - It prevents "stale data" errors where a thread might read an old value from the cache
        //      before the new value from the current tile has landed.
        // 3. Ensuring Data Integrity:
        //    - This is a critical step in the "Cooperative Load" pattern. It guarantees that the
        //      `sharedPositions` array is fully and accurately populated with the current tile's
        //      data before the proximity-checking loop begins.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        // --- Inner Loop: Tile-Relative Proximity Check ---
        // Iterates through the 256 particles currently cached in high-speed shared memory.
        // 1. Local Cache Access:
        //    - Instead of accessing Global VRAM, this loop pulls coordinates from the
        //      `sharedPositions` array located in the threadgroup memory.
        //    - This reduces the total global memory transactions for distance checks by a
        //      factor equal to the BLOCK_SIZE (e.g., 256x faster memory access).
        // 2. Pairwise Comparison:
        //    - Every thread in the group (representing one particle) executes this loop
        //      simultaneously.
        //    - In each iteration `i`, every thread checks its distance against the same
        //      "neighbor" particle stored at `sharedPositions[i]`.
        // 3. Execution Parallelism:
        //    - Because all threads in the group access the same index `i` at the same time,
        //      the GPU hardware can broadcast the data from the shared memory to all
        //      cores, maximizing throughput.
        for (uint i = 0; i < BLOCK_SIZE; i++) {

            // --- Neighbor Index Resolution ---
            // Calculates the absolute global index of the neighbor particle being evaluated.
            // 1. Tile-to-Global Mapping:
            //    - 'tile' represents the global offset of the current block of particles in VRAM.
            //    - 'i' is the local iterator within the current tile (0 to 255).
            //    - Adding them together identifies exactly which particle in the entire system
            //      is being compared against the thread's own particle.
            // 2. Global Uniqueness:
            //    - This 'otherIdx' is compared against the thread's global 'id' in the next step.
            //    - This check is essential to prevent a particle from attempting to calculate
            //      a distance to itself, which would result in a distance of zero and an
            //      invalid line segment.
            // 3. Structured Iteration:
            //    - By reconstructing the global index this way, the kernel maintains a
            //      systematic traversal through the particle list while still benefiting
            //      from the speed of the shared memory cache.
            uint otherIdx = tile + i;
            
            // --- Redundancy and Boundary Filtering ---
            // Filters out invalid particle pairs and prevents duplicate line calculations.
            // 1. Boundary Protection: `otherIdx < particleCount`
            //    - As in the loading phase, this ensures the neighbor index is within
            //      the allocated buffer. This prevents connecting to "empty" slots
            //      at the end of a tile that doesn't perfectly fit the total count.
            // 2. Symmetric Optimization: `otherIdx > id`
            //    - This is the most critical optimization for line generation.
            //    - Without it, Particle A would check its distance to Particle B,
            //      and later, Particle B would check its distance to Particle A.
            //    - By only allowing connections where the neighbor's ID is greater than
            //      the current thread's ID, we ensure each pair is evaluated exactly
            //      once, effectively halving the total workload.
            // 3. Self-Connection Prevention:
            //    - Because `otherIdx` must be strictly greater than `id`, a particle
            //      is mathematically barred from checking the distance to itself.
            if (otherIdx < particleCount && otherIdx > id) {
                
                // --- Local Cache Retrieval (Neighbor Position) ---
                // Fetches the 3D coordinates of a potential neighbor particle from threadgroup memory.
                // 1. High-Bandwidth Access:
                //    - Instead of a Global Memory read (which has high latency), this operation
                //      accesses the 'sharedPositions' array stored on-chip.
                //    - This is the "FAST cache" mentioned in the comment, providing data
                //      nearly as quickly as the thread's own registers.
                // 2. Broadcast Mechanism:
                //    - Within a SIMD group (warp/wavefront), all threads are executing this
                //      instruction at the same time for the same index 'i'.
                //    - The GPU hardware performs a "broadcast" read, where a single fetch
                //      from the shared memory bank serves all 256 threads simultaneously.
                // 3. Mathematical Input:
                //    - The 'otherPos' vector is the second operand needed for the distance
                //      vector calculation ($diff = otherPos - pos$) in the following step.
                float3 otherPos = sharedPositions[i];
                
                // --- Displacement Vector Calculation ---
                // Calculates the spatial delta between the current particle and the neighbor particle.
                // 1. Vector Subtraction:
                //    - Subtracting the neighbor's coordinates ('otherPos') from the current particle's
                //      coordinates ('pos') yields a 'float3' representing the relative distance
                //      along the X, Y, and Z axes.
                // 2. Directional Context:
                //    - While this specific line focuses on the difference, the resulting 'diff'
                //      vector contains the directional information required for the next
                //      mathematical operation (dot product).
                // 3. Preparation for Magnitude:
                //    - This 'diff' vector is the raw input for calculating the squared distance.
                //    - By calculating the difference first, the kernel avoids complex coordinate
                //      geometry in favor of a simple vector magnitude check.
                float3 diff = pos - otherPos;

                // --- Squared Distance Calculation (Optimization) ---
                // Computes the squared magnitude of the displacement vector using a dot product.
                // 1. Dot Product as Magnitude:
                //    - The operation dot(diff, diff) calculates (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z).
                //    - Mathematically, this is equivalent to the square of the Euclidean distance ($|diff|^2$).
                // 2. Avoiding the Square Root (sqrt):
                //    - Standard distance requires $\sqrt{x^2 + y^2 + z^2}$, which is a costly instruction
                //      on GPU hardware.
                //    - By comparing 'distSq' against 'connectRangeSq' (which was also squared earlier),
                //      the kernel achieves the same logical result while skipping the expensive
                //      square root operation entirely.
                // 3. Performance Impact:
                //    - In a loop running hundreds of thousands of times (N²), replacing 'distance()'
                //      with 'dot()' provides a significant boost to the frame rate (FPS).
                float distSq = dot(diff, diff);
                
                // --- Proximity Threshold Validation ---
                // Evaluates if the distance between two particles is within the connection limit.
                // 1. Squared Comparison Logic:
                //    - Both 'distSq' and 'connectRangeSq' are squared values.
                //    - This direct comparison is mathematically identical to comparing raw distance
                //      against a raw threshold, but it maintains the performance gains achieved
                //      by avoiding the 'sqrt()' instruction.
                // 2. Binary Filtering:
                //    - If the condition is false, the GPU ignores the code block inside the 'if'
                //      statement for this specific particle pair.
                //    - If true, it confirms that the two particles are close enough to warrant
                //      a visual connection line in the Plexus effect.
                // 3. Dynamic Thresholding:
                //    - Because 'connectRangeSq' is calculated once at the start of the kernel,
                //      every particle pair in the system is held to the exact same spatial
                //      standard during this frame.
                if (distSq < connectRangeSq) {
                    
                    // --- Scalar Distance Conversion ---
                    // Converts the squared distance back into a linear scalar value for visual calculations.
                    // 1. Root Calculation:
                    //    - The sqrt() function calculates the square root of 'distSq' to retrieve the
                    //      actual Euclidean distance between the two particles.
                    //    - While we avoided this in the previous filtering step for performance, it
                    //      is required here to determine the line's visual properties (like opacity).
                    // 2. Selective Execution:
                    //    - This instruction only executes for particle pairs that have already passed
                    //      the proximity check.
                    //    - By placing 'sqrt()' inside the 'if' block, we ensure that the expensive
                    //      math instruction is only run on the few hundred valid connections, rather
                    //      than the hundreds of thousands of possible pairs.
                    // 3. Precision:
                    //    - The resulting 'dist' value is used to calculate the interpolation factor
                    //      for the line's alpha (transparency), making lines fade out as particles
                    //      drift toward the maximum connection limit.
                    float dist = sqrt(distSq);
                    
                    // --- Range Normalization (0.0 to 1.0) ---
                    // Maps the raw distance into a normalized ratio based on the maximum allowed range.
                    // 1. Scalar Division:
                    //    - The current 'dist' is divided by the 'CONNECTION_DISTANCE' constant.
                    //    - This transforms the absolute spatial measurement (e.g., 15.0 units) into a
                    //      percentage-like value (e.g., 0.75).
                    // 2. Clamping Logic:
                    //    - Because this code is inside the proximity check (dist < CONNECTION_DISTANCE),
                    //      the resulting 'normalizedDist' is guaranteed to be between 0.0 and 1.0.
                    //    - 0.0 represents two particles at the exact same position.
                    //    - 1.0 represents two particles at the absolute limit of their connection range.
                    // 3. Visual Mapping:
                    //    - This value is the primary input for the "Alpha Falloff" calculation.
                    //    - It allows the shader to mathematically fade the line's opacity as the
                    //      particles move apart, preventing the visual pop-in/out of lines.
                    float normalizedDist = dist / CONNECTION_DISTANCE;
                    
                    // --- Value Inversion (Linear Fade Factor) ---
                    // Inverts the normalized distance to create a weight that decreases as distance increases.
                    // 1. Complementary Calculation:
                    //    - Subtracting 'normalizedDist' (which ranges from 0.0 to 1.0) from 1.0 reverses the relationship.
                    //    - If normalizedDist is 0.1 (very close), invert becomes 0.9 (high visibility).
                    //    - If normalizedDist is 0.9 (far away), invert becomes 0.1 (low visibility).
                    // 2. Opacity Pre-calculation:
                    //    - This 'invert' value serves as the base for the line's alpha channel.
                    //    - It ensures that the strongest, most opaque lines are drawn between particles that are closest together.
                    // 3. Mathematical Continuity:
                    //    - Using '1.0 - x' creates a linear slope. This ensures that the transition from fully visible
                    //      to fully invisible is smooth and predictable, which is essential for maintaining
                    //      the organic feel of the Plexus animation.
                    float invert = 1.0 - normalizedDist;

                    // --- Exponential Falloff (Alpha Curve) ---
                    // Applies a power function to the inverted distance to create a non-linear opacity curve.
                    // 1. Non-Linear Mapping:
                    //    - The pow(invert, 2.0) function squares the 'invert' value.
                    //    - This transforms the linear fade into a "quadratic falloff."
                    //    - Mathematically, small values of 'invert' (far particles) become even smaller, while
                    //      large values (near particles) stay relatively high.
                    // 2. Visual Contrast:
                    //    - In practice, this makes the lines disappear much faster as particles move apart.
                    //    - It reduces visual "clutter" in the Plexus effect by ensuring only the closest
                    //      connections are bright, while distant ones fade quickly into the background.
                    // 3. Performance:
                    //    - Squaring a number (x * x) is a very cheap operation for a GPU's floating-point
                    //      unit compared to higher-order power functions or exponential curves.
                    float opacity = pow(invert, 2.0);
                    
                    // --- Visibility Threshold Filtering ---
                    // A final optimization to prevent the GPU from processing lines that are too faint to be seen.
                    // 1. Noise Reduction:
                    //    - Even if two particles are within 'CONNECTION_DISTANCE', their 'opacity' might be
                    //      negligible (e.g., 0.001).
                    //    - This check ensures the system doesn't waste memory bandwidth or draw calls on
                    //      "ghost lines" that contribute nothing to the final visual result.
                    // 2. Performance Safeguard:
                    //    - The line buffer has a fixed capacity. By filtering out nearly invisible lines,
                    //      we save space for more important, brighter connections.
                    //    - This reduces the pressure on the atomic counter and global memory writes.
                    // 3. Visual Clarity:
                    //    - It creates a "cleaner" look by ensuring that lines only appear once they
                    //      reach a meaningful brightness level, avoiding a messy, hazy appearance
                    //      around the edges of particle clusters.
                    if (opacity > MIN_LINE_VISIBILITY) {

                        // --- Atomic Index Reservation (Thread-Safe Buffer Management) ---
                        // Safely reserves two consecutive slots in the global line vertex buffer.
                        // 1. Handling Concurrency:
                        //    - Hundreds of threads may find a valid connection simultaneously. If they all tried to
                        //      write to the same "next available" index, they would overwrite each other (a Race Condition).
                        //    - 'atomic_fetch_add_explicit' is a hardware-level instruction that ensures only one
                        //      thread can access and increment the '&vertexCount' variable at a single moment.
                        // 2. Reserving a Line:
                        //    - We add '2' because a line segment is defined by two vertices (Start and End).
                        //    - The function returns the *original* value before the addition, which the current
                        //      thread uses as its starting 'index'. The next thread will receive the value + 2.
                        // 3. Performance (`memory_order_relaxed`):
                        //    - Using 'relaxed' order is the most efficient atomic setting. It ensures the
                        //      increment is atomic but doesn't force a strict synchronization of all other
                        //      memory variables, which is acceptable here since we only care about getting
                        //      a unique ID.
                        // 4. Overflow Protection (Implicit):
                        //    - This 'index' will be used to write into the 'lineVertices' buffer. In a
                        //      production environment, you would typically check if 'index + 2' exceeds
                        //      the buffer capacity before writing.
                        uint index = atomic_fetch_add_explicit(&vertexCount, 2, memory_order_relaxed);

                        // --- Buffer Overflow Prevention ---
                        // Ensures the atomic index does not exceed the pre-allocated memory of the line buffer.
                        // 1. Memory Safety:
                        //    - The `lineVertices` buffer has a fixed size (e.g., 200,000 vertices) allocated on the CPU side.
                        //    - If the particle density is high, the `atomic_fetch_add` might return an index that points
                        //      beyond that allocation. Writing to such an index would cause a "GPU Reset" or
                        //      "Illegal Memory Access" crash.
                        // 2. The `MAX_SAFE_LINE_INDEX` Constant:
                        //    - This is typically set to `(Total Capacity - 2)`.
                        //    - This check acts as a "safety valve," allowing the simulation to continue even if
                        //      the lines exceed the maximum limit; the extra lines are simply not drawn.
                        // 3. Robustness:
                        //    - This is crucial for real-time apps where particle counts or connection distances
                        //      might be tweaked dynamically. It prevents the app from crashing when the
                        //      screen gets "too busy."
                        if (index < MAX_SAFE_LINE_INDEX) {
                            // --- Vertex 1 Composition: Start Point ---
                            // Packs the 3D position and the calculated alpha into the first slot of the line segment.
                            // 1. Vector Packing (float3 to float4):
                            //    - The buffer expects a 'float4' to represent a vertex.
                            //    - We combine the 'pos' (x, y, z) of the current particle with the 'opacity'
                            //      scalar, which occupies the 'w' (or alpha) component of the vector.
                            // 2. Fragment Shader Integration:
                            //    - By storing opacity directly within the vertex data, the subsequent Render
                            //      Pipeline can read this value and apply it to the fragment color.
                            //    - This allows for "per-vertex transparency," which is the secret to the
                            //      smoothly fading lines in the Plexus effect.
                            // 3. Memory Mapping:
                            //    - 'lineVertices[index]' targets the exact memory location reserved by the
                            //      atomic operation. Because each segment is two vertices, this is
                            //      always the "Start" vertex of the pair.
                            lineVertices[index]     = float4(pos, opacity);

                            // --- Vertex 2 Composition: End Point ---
                            // Packs the neighbor's 3D position and the same opacity into the second slot to complete the segment.
                            // 1. Segment Completion:
                            //    - A line primitive in Metal (using 'primitiveTypeLine') requires pairs of vertices.
                            //    - By writing to 'index + 1', we provide the "target" coordinate for the line that started at 'index'.
                            // 2. Consistent Opacity:
                            //    - We use the same 'opacity' value for both vertices in this segment.
                            //    - This ensures the line has a uniform brightness from start to finish. If we used different
                            //      values, the GPU's rasterizer would interpolate (gradient) the transparency along the line.
                            // 3. Coordinate Source:
                            //    - Note that 'otherPos' was pulled from the 'sharedPositions' FAST cache earlier.
                            //    - This final write operation completes the data path:
                            //      Global VRAM -> Shared Threadgroup Memory -> Local Register -> Output Line Buffer.
                            lineVertices[index + 1] = float4(otherPos, opacity);
                        }
                    }
                }
            }
        }
        
        // --- Post-Iteration Barrier ---
        // Synchronizes threads at the end of the inner proximity loop before the next tile is loaded.
        // 1. Loop Continuity:
        //    - This barrier is placed inside the 'tile' loop but after the 'i' loop.
        //    - It ensures that every thread has finished all its distance checks for the current 256-particle
        //      tile before any thread is allowed to move to the next iteration of the outer loop.
        // 2. Preventing Data Overwrites:
        //    - Without this barrier, a fast thread could circle back to the top of the 'tile' loop and start
        //      overwriting the 'sharedPositions' array with data from the *next* tile while slower threads
        //      are still reading the *current* tile's data.
        //    - This "Race Condition" would cause the slower threads to calculate distances against
        //      incorrect, mismatched particle coordinates.
        // 3. Hardware Discipline:
        //    - By enforcing this "stop-and-wait" point, the kernel maintains perfect data alignment between
        //      Global Memory loads and local shared memory processing throughout the entire simulation.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- VERTEX SHADER: Line Projection & Styling ---
// This function transforms calculated 3D line segments into 2D screen geometry.
// It bridges the gap between the raw Compute data and the final visual pixels.
// 1. Fixed-Function Pipeline Integration:
//    - This executes for every vertex in your line buffer (Vertex A and Vertex B).
//    - The GPU's "Rasterizer" will take the output of two vertex calls and
//      mathematically "connect the dots" to draw a line on your screen.
// 2. The Parameter Breakdown:
//    - `vid [[vertex_id]]`: The unique index of the current vertex. It acts as the
//      "pointer" to pull the correct data from the large line buffer.
//    - `lineData [[buffer(0)]]`: The VRAM buffer containing the (x, y, z, opacity)
//      values written by the Compute Kernel in the previous stage.
//    - `uniforms [[buffer(1)]]`: Contains the View and Projection matrices. This
//      is the "Camera Lens" through which the 3D particles are viewed.
//    - `params [[buffer(2)]]`: Global styling settings, such as the base line
//      color or thickness multipliers controlled from your Swift UI.
vertex VertexOut line_vertex(uint vid [[vertex_id]],
                             const device float4 *lineData [[buffer(0)]],
                             constant Uniforms &uniforms [[buffer(1)]],
                             constant PlexusParams &params [[buffer(2)]]
                             ) {
    // --- Rasterization Interface (Output Struct) ---
    // Initializes the data package that will be sent to the GPU's fixed-function hardware.
    // 1. Storage Allocation:
    //    - 'VertexOut' is a custom struct (typically containing a 'float4 position'
    //      and a 'float4 color').
    //    - By creating this instance, we prepare a container to hold the transformed
    //      geometry and visual attributes for this specific vertex.
    // 2. Fragment Linkage:
    //    - Everything stored in this 'out' variable will be interpolated by the
    //      rasterizer. This means if Vertex A is bright and Vertex B is dim, the
    //      hardware automatically calculates the gradient for every pixel in between.
    // 3. Pipeline Requirements:
    //    - Metal requires at least one field in this struct to be marked with
    //      [[position]]. This tells the GPU which part of the data should be used
    //      to determine the final pixel coordinates on the screen.
    VertexOut out;

    // --- Vertex Buffer Access ---
    // Fetches the specific particle data required for this individual vertex execution.
    // 1. Indexed Lookup:
    //    - The `vid` (Vertex ID) acts as a direct pointer into the `lineData` buffer.
    //    - Because this is a `device` buffer, the GPU performs a high-bandwidth memory
    //      read to pull the 16-byte package (float4) into the shader's local registers.
    // 2. Data Alignment:
    //    - By using `float4`, we ensure the data is "SIMD-aligned." This allows the
    //      GPU to fetch all four components (X, Y, Z, and Opacity) in a single
    //      memory transaction, maximizing throughput.
    // 3. The "Plexus" Connection:
    //    - Every two vertices fetched (e.g., vid 0 and 1) represent the start and
    //      end points of a single connection line that was mathematically
    //      validated in the previous Compute stage.
    float4 data = lineData[vid];
    
    // --- Positional Extraction ---
    // Isolates the 3D spatial coordinates from the packed 4D vertex data.
    // 1. Swizzling:
    //    - The '.xyz' syntax is a "swizzle" operation. It strips away the fourth
    //      component (opacity) and creates a 'float3' containing only the
    //      Cartesian coordinates.
    // 2. Space Definition:
    //    - At this point, 'pos' is in "World Space" or "Model Space." These are the
    //      raw coordinates where the particle exists in your 3D simulation before
    //      considering the camera's perspective.
    // 3. Precision:
    //    - Keeping this as a 'float3' for now ensures that when we perform matrix
    //      multiplication in the next step, the math correctly accounts for
    //      3D translation and rotation.
    float3 pos = data.xyz;
    
    // --- Attribute Extraction: Opacity ---
    // Isolates the transparency weight stored in the fourth component of the vector.
    // 1. Scalable Transparency:
    //    - The '.w' component (or alpha) was calculated in the compute kernel
    //      based on the distance between two particles.
    //    - A value near 1.0 indicates particles are very close (opaque),
    //      while a value near 0.0 indicates they are at the limit of
    //      their connection range (nearly transparent).
    // 2. Fragment Input Preparation:
    //    - This 'alpha' value is the "visual glue" of the Plexus effect.
    //      By extracting it here, we can multiply it with the base
    //      color to ensure the line fades naturally into the background.
    // 3. Normalized Range:
    //    - Since this was pre-calculated and clamped, it is guaranteed
    //      to be a safe multiplier for color channels, preventing
    //      over-exposure or illegal color values.
    float alpha = data.w;
    
    // --- Model-to-World Transformation ---
    // Converts the particle's local coordinates into the global 3D "World Space."
    // 1. Homogeneous Coordinates:
    //    - We upgrade the 'float3 pos' to a 'float4' by adding a 1.0 in the 'w' component.
    //    - This is mathematically necessary to allow the 4x4 'modelMatrix' to perform
    //      "Translation" (moving the object) in addition to rotation and scaling.
    // 2. Scene Placement:
    //    - The 'uniforms.modelMatrix' represents the position, rotation, and scale
    //      of the entire Plexus system within your 3D scene.
    //    - Multiplying by this matrix places the particle at its final "real-world"
    //      location before the camera looks at it.
    // 3. Intermediate Geometry:
    //    - The resulting 'worldPos' is often used for lighting calculations or
    //      distance-from-camera effects, as it represents the true 3D position
    //      independent of the lens perspective.
    float4 worldPos = uniforms.modelMatrix * float4(pos, 1.0);

    // --- World-to-View Transformation ---
    // Converts the 3D world coordinates into "Camera Space" (Eye Space).
    // 1. Camera Alignment:
    //    - The 'viewMatrix' represents the inverse of the camera's position and orientation.
    //    - Multiplying 'worldPos' by this matrix shifts the entire universe so that
    //      the camera sits at the origin (0,0,0) looking down the negative Z-axis.
    // 2. Depth Orientation:
    //    - In this 'viewPos' vector, the Z-component now represents the literal
    //      distance of the particle from the camera lens.
    //    - This is crucial for "Depth Testing," ensuring that particles behind
    //      other objects are correctly hidden.
    // 3. Relative Positioning:
    //    - Every particle in the Plexus is now defined relative to where the
    //      user is "standing" in the virtual 3D world.
    float4 viewPos = uniforms.viewMatrix * worldPos;

    // --- View-to-Clip Transformation (Projection) ---
    // The final mathematical step that applies the "Camera Lens" to the 3D scene.
    // 1. Perspective Application:
    //    - The 'projectionMatrix' maps the 3D "View Space" into 2D "Clip Space."
    //    - It applies the perspective effect: objects with a larger Z-depth are
    //      scaled smaller, creating the illusion of distance on a flat screen.
    // 2. The Clip Space Volume:
    //    - This transformation maps all visible coordinates into a canonical
    //      cube ranging from -1.0 to 1.0.
    //    - Anything falling outside this range is "clipped" by the GPU hardware
    //      and not rendered, which is a major performance optimization.
    // 3. System Output:
    //    - We assign this to 'out.position'. The GPU's hardware rasterizer looks
    //      specifically for this field to determine which pixels on your iPhone
    //      or Mac screen should be lit up to form the line.
    out.position = uniforms.projectionMatrix * viewPos;
    
    // --- Luminance Enhancement (Brightness Boost) ---
    // Adjusts the intensity of the connection line to ensure visual prominence.
    // 1. Scalar Amplification:
    //    - We multiply the distance-based 'alpha' by 'LINE_BRIGHTNESS_BOOST' (a constant or uniform).
    //    - This allows for "over-brightening" the lines, which is essential when
    //      working with dark backgrounds or when a glowing, "neon" aesthetic is desired.
    // 2. Artistic Control:
    //    - By isolating this multiplier, you can fine-tune the Plexus density
    //      without changing the physical connection range. Higher values make the
    //      web of lines look more energetic and solid.
    // 3. Preparation for Final Color:
    //    - The resulting 'finalAlpha' is still a weight. Even if it exceeds 1.0 here,
    //      the subsequent color multiplication and the GPU's fixed-function
    //      blending unit will handle the saturation into the final pixels.
    float finalAlpha = alpha * LINE_BRIGHTNESS_BOOST;
    
    // --- Depth-Based Visibility Attenuation ---
    // Calculates a fade factor based on the vertex's distance from the camera.
    // 1. Z-Depth Isolation:
    //    - We use 'viewPos.z' because, in Camera Space, the Z-value represents the
    //      linear distance from the lens to the particle.
    // 2. Smooth Transition (smoothstep):
    //    - This function creates a smooth Hermite interpolation between 0.0 and 1.0.
    //    - If the line is closer than 'LINE_DEPTH_FADE_START', 'frontFactor' is 0.0.
    //    - If it is further than 'LINE_DEPTH_FADE_END', it is 1.0.
    //    - In between, it creates a soft gradient.
    // 3. Preventing Visual Popping:
    //    - This is often used to fade out lines that get too close to the "near plane"
    //      of the camera, preventing geometry from abruptly disappearing or
    //      clipping into the viewer's face.
    float frontFactor = smoothstep(LINE_DEPTH_FADE_START, LINE_DEPTH_FADE_END, viewPos.z);
    
    // --- Depth Opacity Mapping ---
    // Establishes a "minimum visibility" floor for lines regardless of their distance.
    // 1. Clamping Logic:
    //    - The 'max' function compares the 'frontFactor' (our smooth depth fade)
    //      against 'LINE_BACK_OPACITY' (a constant, e.g., 0.2).
    //    - This ensures the multiplier never drops to zero. Even if a line is
    //      very far away, it will retain a faint, ghostly visibility.
    // 2. Maintaining Visual Depth:
    //    - By preventing distant lines from disappearing completely, the scene
    //      retains a sense of "infinite" depth and complexity.
    //    - This creates a layered look where foreground lines are vibrant, while
    //      background lines form a subtle, atmospheric web.
    // 3. Artistic Balance:
    //    - 'LINE_BACK_OPACITY' acts as the "ambient" visibility of the Plexus.
    //      Adjusting this value allows you to control how much the background
    //      structure contributes to the overall composition.
    float depthMultiplier = max(frontFactor, LINE_BACK_OPACITY);
    
    // --- Final Alpha Integration & Normalization ---
    // Merges the distance-based transparency with the depth fade and a master intensity factor.
    // 1. Multiplicative Composition:
    //    - We scale the existing 'finalAlpha' (which already contains distance and brightness boost)
    //      by our 'depthMultiplier'.
    //    - This applies the "Camera Distance" logic, ensuring that lines further away or too
    //      close to the near-plane are appropriately dimmed compared to the focal area.
    // 2. The 1.5 Scaler (Global Gain):
    //    - This acts as a final "Gain" or "Exposure" adjustment.
    //    - It compensates for the potential dimming caused by the depth-fade math,
    //      ensuring the core Plexus connections remain punchy and vibrant.
    // 3. Preparation for Color Masking:
    //    - After this line, 'finalAlpha' represents the absolute transparency of the vertex.
    //    - When applied to the RGB channels in the next step, it dictates exactly how
    //      much this line will contribute to the final pixel color on the screen.
    finalAlpha *= depthMultiplier * 1.5;
    
    // --- Safe Range Normalization (Clamping) ---
    // Enforces strict boundaries on the transparency value to prevent rendering artifacts.
    // 1. Hardware Compliance:
    //    - Transparency (Alpha) is mathematically valid only between 0.0 (invisible)
    //      and 1.0 (fully opaque).
    //    - Because we applied a 'LINE_BRIGHTNESS_BOOST' and a '1.5' gain earlier,
    //      'finalAlpha' could potentially exceed 1.0. This 'clamp' ensures the
    //      value stays within the legal hardware range.
    // 2. Preventing Color Over-Saturation:
    //    - Values above 1.0 can cause unexpected behavior in the GPU's blending unit,
    //      such as "clipping" the color to white or causing artifacts in the
    //      accumulation buffer.
    // 3. Visual Consistency:
    //    - By capping the value at 1.0, we ensure that even the brightest
    //      connections maintain the intended hue of your 'lineColor' rather
    //      than blowing out into a flat, solid block.
    finalAlpha = clamp(finalAlpha, 0.0, 1.0);

    out.pointSize = 0.0;
    out.color = params.linesColor;
    out.color.a *= finalAlpha;
    out.isDot = 0.0;
    
    return out;
}

// --- PARTICLE VERTEX SHADER: Point Sprite Generation ---
// This function handles the rendering of the individual nodes (points)
// that form the backbone of the Plexus web.
// 1. Point Primitive Rendering:
//    - Unlike the line shader, which processes pairs of vertices, this shader
//      typically processes one vertex per particle to draw a "Point" or "Sprite."
//    - In the Swift side, you would call 'drawPrimitives' with '.point' type.
// 2. Parameter Breakdown:
//    - `vid [[vertex_id]]`: The index used to look up the particle's current
//      state from the main simulation buffer.
//    - `particles [[buffer(0)]]`: The persistent array where the Compute Kernel
//      stores updated (x, y, z) positions for every frame.
//    - `uniforms [[buffer(1)]]`: The camera and projection data used to scale
//      the points based on their distance from the viewer.
//    - `params [[buffer(2)]]`: Global settings for the dots, such as 'particleSize'
//      and the base color.
vertex VertexOut particle_vertex(uint vid [[vertex_id]],
                                 const device Particle *particles [[buffer(0)]],
                                 constant Uniforms &uniforms [[buffer(1)]],
                                 constant PlexusParams &params [[buffer(2)]]
                                 ) {
    // --- Rasterization Interface (Output Struct) ---
    // Initializes the data package that will be sent to the GPU's fixed-function hardware.
    // 1. Storage Allocation:
    //    - 'VertexOut' is the custom structure that bridges the Vertex and Fragment stages.
    //    - By creating this instance, we prepare a container to hold the transformed
    //      geometry and visual attributes for this specific particle node.
    // 2. Fragment Pipeline Linkage:
    //    - Everything stored in this 'out' variable is passed to the rasterizer.
    //    - For particles (Point Primitives), the GPU uses the 'position' to center a
    //      square or circle on the screen and assigns the 'color' to that shape.
    // 3. Hardware Requirements:
    //    - Metal requires at least one field in this struct to be marked with the
    //      [[position]] attribute. This tells the GPU exactly which pixel coordinates
    //      correspond to this particle in the 2D viewport.
    VertexOut out;

    // --- Particle State Lookup ---
    // Retrieves the current 3D coordinates of the specific particle being rendered.
    // 1. Array Indexing:
    //    - The GPU uses the 'vid' (Vertex ID) to jump to the exact memory address
    //      within the 'particles' buffer for this specific entity.
    //    - Because this is 'device' memory, the GPU pulls the (x, y, z) data from
    //      global VRAM directly into the vertex shader's registers.
    // 2. Synchronization with Simulation:
    //    - This 'position' is the direct result of the math performed in your
    //      Compute Kernel (rotation, velocity, etc.).
    //    - Fetching it here ensures that the "dots" are perfectly aligned with
    //      the "lines" we rendered in the previous draw call.
    // 3. Coordinate Space:
    //    - At this stage, 'pos' is in "Model Space." It represents the particle's
    //      location relative to the center of the Plexus system, before any
    //      camera or perspective transformations are applied.
    float3 pos = particles[vid].position;

    // --- Model-to-World Transformation ---
    // Converts the particle's local coordinates into the global 3D "World Space."
    // 1. Homogeneous Coordinates:
    //    - We expand the 'float3 pos' to a 'float4' by appending a 1.0 (the 'w' component).
    //    - This is essential for 4x4 matrix math; without that 1.0, the matrix
    //      could only rotate or scale the particle, but it wouldn't be able to
    //      "Translate" (move) it to its specific location in the scene.
    // 2. Global Scene Placement:
    //    - The 'uniforms.modelMatrix' carries the specific transformation data
    //      for the entire Plexus object (position, rotation, and scale).
    //    - This step ensures that if you move the entire Plexus "actor" in your
    //      Swift code, every individual particle moves correctly in unison.
    // 3. Coordinate Fidelity:
    //    - The resulting 'worldPos' represents where the particle actually "lives"
    //      in the virtual world, providing a stable reference point before
    //      the camera's lens math is applied.
    float4 worldPos = uniforms.modelMatrix * float4(pos, 1.0);

    // --- World-to-View Transformation ---
    // Converts the 3D world coordinates into "Camera Space" (Eye Space).
    // 1. Camera Relative Positioning:
    //    - The 'viewMatrix' is the inverse of the camera's location and rotation.
    //    - By multiplying 'worldPos' by this matrix, we redefine the entire scene
    //      so that the camera sits at the origin (0, 0, 0) and looks down the Z-axis.
    // 2. Depth Determination (Z-Axis):
    //    - After this transformation, 'viewPos.z' represents the literal distance
    //      of the particle from the lens.
    //    - This value is essential for "Perspective Division" and "Size Attenuation,"
    //      allowing us to make closer particles appear larger than distant ones.
    // 3. Occlusion Readiness:
    //    - Having coordinates in View Space is the standard prerequisite for
    //      performing clipping (removing objects behind the camera) and
    //      calculating depth-of-field effects.
    float4 viewPos = uniforms.viewMatrix * worldPos;

    // --- View-to-Clip Transformation (Projection) ---
    // The final mathematical stage that applies the "Camera Lens" to the particle.
    // 1. Perspective Mapping:
    //    - The 'projectionMatrix' maps the 3D "View Space" into 2D "Clip Space."
    //    - It performs the math that creates the illusion of depth: objects
    //      further away (larger Z) are pushed closer to the center of the screen,
    //      making them appear smaller relative to the foreground.
    // 2. The Viewing Frustum:
    //    - Any particle with coordinates falling outside the range of -1.0 to 1.0
    //      in this space is "clipped" (discarded). This ensures the GPU doesn't
    //      waste resources trying to render particles that are behind the user
    //      or off to the sides.
    // 3. Hardware Assignment:
    //    - We assign this result to 'out.position'. The Metal rasterizer uses
    //      this specifically to calculate the exact X/Y pixel coordinates on
    //      your device's screen.
    out.position = uniforms.projectionMatrix * viewPos;
    
    // --- Depth-Based Visibility Logic ---
    // Calculates a normalized factor to control the particle's fade-in based on its proximity.
    // 1. Z-Depth Isolation:
    //    - We examine 'viewPos.z', which represents the particle's distance from the camera.
    //    - In Metal's camera space, this value allows us to distinguish between
    //      foreground "hero" particles and background "atmospheric" particles.
    // 2. Smooth Interpolation (smoothstep):
    //    - This function generates a smooth S-curve transition between 0.0 and 1.0.
    //    - If the particle is closer than 'DOT_DEPTH_FADE_START', the result is 0.0.
    //    - If it is further than 'DOT_DEPTH_FADE_END', the result is 1.0.
    //    - This effectively "softens" the appearance of particles as they approach
    //      the camera's near-clip plane, preventing them from popping in abruptly.
    // 3. Rendering Polish:
    //    - By using 'smoothstep' instead of a linear ramp, we get a more organic,
    //      cinematic transition that mimics how light naturally enters a camera lens.
    float frontFactor = smoothstep(DOT_DEPTH_FADE_START, DOT_DEPTH_FADE_END, viewPos.z);

    // --- Minimum Visibility Threshold ---
    // Establishes a "baseline" opacity to ensure distant particles remain visible.
    // 1. Clamping the Floor:
    //    - The `max` function compares the `frontFactor` (the result of our depth fade)
    //      against `DOT_BACK_OPACITY` (a constant, e.g., 0.15).
    //    - This logic ensures that even if a particle is far enough away to trigger
    //      a 0.0 from the `smoothstep`, it will still be rendered with a faint,
    //      ghostly presence.
    // 2. Maintaining Structural Integrity:
    //    - By enforcing a minimum opacity, the Plexus effect retains its
    //      geometric volume. If distant dots disappeared completely, the
    //      background of the simulation would look "empty" or "broken."
    // 3. Depth Layering:
    //    - This creates a visual hierarchy: foreground particles are bright
    //      and solid, while background particles form a subtle, supportive
    //      mist that adds scale to the environment.
    float finalAlpha = max(frontFactor, DOT_BACK_OPACITY);

    out.pointSize = DOT_SIZE;
    out.color = params.particlesColor;
    out.color.a *= finalAlpha;
    out.isDot = 1.0;
    
    return out;
}


// --- FRAGMENT SHADER: Per-Pixel Rasterization & Shape Definition ---
// This function determines the final color and shape of every pixel
// within the geometric primitives (Lines or Points) defined by the Vertex stage.
// 1. Rasterization Context:
//    - This executes millions of times per second—once for every pixel
//      covered by your geometry on the device screen.
//    - It is the "finishing school" of the pipeline, where raw math becomes
//      visible light.
// 2. The Parameter Breakdown:
//    - `in [[stage_in]]`: The data package received from the Vertex Shader.
//      Crucially, the values here (like color and position) have been
//      interpolated by the GPU hardware across the surface of the primitive.
//    - `pointCoord [[point_coord]]`: A specialized coordinate system (0.0 to 1.0)
//      used only when drawing Points. It allows us to treat a square "Point"
//      as a canvas to draw custom shapes, like circles or glowing soft dots.
fragment float4 plexus_fragment(VertexOut in [[stage_in]],
                                float2 pointCoord [[point_coord]]) {
    // --- Fragment Data Initialization ---
    // Inherits the interpolated color attributes from the preceding Vertex stage.
    // 1. Hardware Interpolation:
    //    - The `in.color` value isn't just a static copy; it is the result of
    //      the GPU's "Rasterizer" blending the colors between vertices.
    //    - For lines, this creates a smooth gradient. For particles, it
    //      provides the specific color calculated for that individual node.
    // 2. Per-Pixel Execution:
    //    - This assignment occurs for every single pixel covered by the
    //      primitive. By starting with the vertex color, we ensure that the
    //      visual "intent" (like depth-fading or distance-alpha) is preserved
    //      at the pixel level.
    // 3. Foundation for Effects:
    //    - Setting `finalColor` here provides the base RGBA values.
    //      Any subsequent logic—like drawing circular dots or adding a
    //      glow—will modify this initial color before the pixel hits the screen.
    float4 finalColor = in.color;
    
    // --- Primitive Branching (Type Detection) ---
    // Distinguishes between "Line" pixels and "Particle" pixels within a shared shader.
    // 1. Conditional Logic:
    //    - Since we use the same Fragment Shader for both lines and dots, we check the
    //      'isDot' flag (sent from the Vertex stage).
    //    - We use `> 0.5` instead of `== 1` to safely handle the potential floating-point
    //      interpolation used during the rasterization process.
    // 2. Specialized Processing:
    //    - This 'if' block acts as a gateway. If the current pixel belongs to a
    //      particle (Point Sprite), we enter a specific logic path to handle
    //      circular shaping and soft-edge anti-aliasing.
    // 3. Pipeline Efficiency:
    //    - By branching here, we avoid performing expensive distance calculations
    //      (needed for circles) on line segments where they aren't applicable,
    //      saving precious GPU cycles.
    if (in.isDot > 0.5) {
        
        // --- Procedural Geometry: Distance Estimation ---
        // Calculates the distance of the current pixel from the center of the point sprite.
        // 1. Point Coordinate System:
        //    - 'pointCoord' provides a local (u, v) space for the point primitive,
        //      ranging from (0.0, 0.0) at the top-left to (1.0, 1.0) at the bottom-right.
        //    - The center of this square is mathematically (0.5, 0.5).
        // 2. Euclidean Distance Math:
        //    - The `distance()` function calculates the length of the vector between
        //      the current pixel and the center.
        //    - This is the fundamental step for "SDF" (Signed Distance Field) rendering,
        //      allowing us to treat a flat square as a radial field.
        // 3. Shape Foundation:
        //    - This 'dist' value tells us exactly where the pixel lies relative to the
        //      particle's core. Values < 0.5 are inside the circle; values > 0.5
        //      are outside in the "corners" of the square sprite.
        float dist = distance(pointCoord, float2(0.5, 0.5));
        
        // --- Fragment Discard (Alpha Clipping) ---
        // Mathematically carves a circular shape out of the default square point sprite.
        // 1. Conditional Termination:
        //    - The `discard_fragment()` instruction tells the GPU to immediately stop
        //      processing this pixel and write nothing to the frame buffer.
        //    - By discarding any pixel where the 'dist' from the center is greater
        //      than our 'DOT_RADIUS' (usually 0.5), we effectively "delete" the
        //      corners of the square.
        // 2. Hardware Early-Exit:
        //    - Discarding is an efficient way to handle transparency for simple shapes.
        //      The pixel doesn't undergo further blending or depth testing, saving
        //      bandwidth.
        // 3. Binary Edges:
        //    - This approach creates a "hard" edge. Every pixel is either 100%
        //      visible or 100% gone, resulting in clean, sharp-edged particles.
        if (dist > DOT_RADIUS) discard_fragment();
        
        // --- Edge Anti-Aliasing & Softness ---
        // Creates a smooth radial falloff to prevent jagged edges and simulate a "glow."
        // 1. Threshold Mapping:
        //    - 'smoothstep' looks at the current 'dist' relative to two boundaries:
        //      - DOT_SMOOTH_START: Where the particle begins to fade (e.g., 0.4).
        //      - DOT_SMOOTH_END: Where the particle becomes fully invisible (e.g., 0.5).
        // 2. The Inversion (1.0 - x):
        //    - Smoothstep returns 0.0 inside the start and 1.0 outside the end.
        //    - By subtracting it from 1.0, we invert this: the center becomes 1.0 (solid)
        //      and the edges fade gracefully to 0.0 (transparent).
        // 3. Visual "Aura":
        //    - This technique eliminates "aliasing" (the stair-step effect on pixels).
        //    - It gives your Plexus nodes a more organic, light-based feel rather than
        //      looking like harsh digital squares.
        float alphaSmooth = 1.0 - smoothstep(DOT_SMOOTH_START, DOT_SMOOTH_END, dist);
        
        // --- Final Alpha Modulation ---
        // Combines the procedural shape transparency with the particle's global opacity.
        // 1. Per-Pixel Alpha Blending:
        //    - We multiply the existing alpha (calculated in the Vertex stage for depth fading)
        //      by our new 'alphaSmooth' (the radial gradient).
        //    - This ensures that a particle in the far distance is not only faded globally
        //      but still maintains its soft, circular edges locally.
        // 2. Hardware Blending Preparation:
        //    - This 'finalColor.a' value is what the GPU's "Blender" unit uses to determine
        //      how much of this pixel's color to mix with the pixels already in the
        //      framebuffer (the background).
        // 3. Composite Result:
        //    - The result is a "pre-multiplied" or "weighted" alpha that creates
        //      the illusion of a smooth, glowing orb. Even if the center is fully
        //      opaque, the edges transition perfectly into the underlying scene.
        finalColor.a *= alphaSmooth;
    }
    
    return finalColor;
}
