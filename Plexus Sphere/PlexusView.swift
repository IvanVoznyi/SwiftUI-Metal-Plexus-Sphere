import SwiftUI
import MetalKit
import simd

struct PlexusView: UIViewRepresentable {
    var linesColor: Color = Color.black
    var particlesColor: Color = Color.black
    var rotatingSpeed: CGFloat = 0.002
    var particlesSpeed: CGFloat = 0.45
    
    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.delegate = context.coordinator
        view.device = context.coordinator.device
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        
        view.isOpaque = false
        view.backgroundColor = .clear
        // Note: 'sampleCount' setter removed to avoid iOS 16 crash issues.
        // If MSAA is needed, it must be set in the pipeline descriptor too.
        return view
    }
    
    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.linesColor = linesColor.toSIMD4()
        context.coordinator.particlesColor = particlesColor.toSIMD4()
        context.coordinator.rotatingSpeed = Float(rotatingSpeed)
        context.coordinator.particlesSpeed = Float(particlesSpeed)
    }
    
    func makeCoordinator() -> Coordinator { Coordinator() }
    
    class Coordinator: NSObject, MTKViewDelegate {
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        var linesColor: SIMD4<Float> = SIMD4(0.0, 0.0, 0.0, 1.0)
        var particlesColor: SIMD4<Float> = SIMD4(0.0, 0.0, 0.0, 1.0)
        var rotatingSpeed: Float = 0.002
        var particlesSpeed: Float = 0.45
        
        // --- GPU Hardware Interface ---
        // The root object that represents the physical graphics processing unit (GPU) of the device.
        // 1. Acts as the primary factory for creating all other Metal objects (Command Queues, Buffers,
        //    Textures, and Pipelines).
        // 2. It serves as the direct abstraction layer between your Swift code (running on the CPU)
        //    and the underlying graphics hardware, handling memory allocation and feature support.
        // 3. Initialized once at startup (via MTLCreateSystemDefaultDevice), it establishes the
        //    fundamental connection required to issue any commands to the graphics card.
        var device: MTLDevice!
        
        // --- GPU Work Submission Queue ---
        // Acts as the ordered submission channel through which the CPU sends instructions to the GPU.
        // 1. It manages a serial list of 'Command Buffers', ensuring that tasks (like computing particle
        //    physics or rendering the frame) are executed in the correct sequence.
        // 2. It serves as an asynchronous 'Traffic Controller': The CPU quickly adds commands to this queue
        //    and returns to other work, while the GPU picks them up and processes them as fast as it can.
        // 3. Essential for the loop: Every frame, we ask this queue to create a new Command Buffer,
        //    encode our work into it, and then 'commit' it back to the queue for execution.
        var queue: MTLCommandQueue!
        
        // --- Compiled Compute Kernel State ---
        // Contains the compiled, executable version of the 'plexus_compute_optimized' kernel function.
        // 1. Acts as the 'Brain' of the simulation: It holds the specific machine instructions required
        //    to run the physics math (updating positions, calculating distances) on the GPU.
        // 2. Pre-Compiled Efficiency: Converting human-readable Metal code into GPU machine code is expensive,
        //    so we create this object once at startup to avoid recompiling every frame.
        // 3. When set on the Command Encoder, it essentially tells the GPU: "For the next dispatch of threads,
        //    use THIS specific logic to process the data."
        var computeState: MTLComputePipelineState!
        
        // --- Compiled Line Rendering Pipeline ---
        // Encapsulates the complete configuration state required to draw the connection lines.
        // 1. Shader Linking: It creates a hard link between the 'line_vertex' function (which positions the lines)
        //    and the 'plexus_fragment' function (which colors them), fusing them into one actionable pipeline.
        // 2. Fixed-Function State: It locks in critical rendering settings like Additive Blending and Pixel Formats,
        //    dictating exactly how the transparent lines should visually stack and glow on top of each other.
        // 3. Context Switching: When set on the Render Encoder, it effectively switches the GPU's "toolset"
        //    from drawing dots to drawing lines, preparing it to interpret the data in 'lineBuffer' correctly.
        var renderLineState: MTLRenderPipelineState!
        
        // --- Compiled Dot Rendering Pipeline ---
        // Contains the specialized graphics configuration required to draw the individual particles.
        // 1. Shader Fusion: It acts as the 'connector' that binds the 'particle_vertex' shader (which calculates
        //    screen position and sets point size) to the 'plexus_fragment' shader (which shapes the round, soft circle).
        // 2. Point Primitive Handling: Unlike the line pipeline, this state prepares the GPU to interpret vertices
        //    as 'Point Primitives'—where a single 3D coordinate is automatically expanded into a 2D square
        //    facing the camera, allowing us to draw spheres without needing complex meshes.
        // 3. State Switching: When encoded, it tells the GPU: "Switch modes. Stop drawing connected lines,
        //    and for the next command, treat every data point as an independent, glowing orb."
        var renderDotState: MTLRenderPipelineState!
        
        // --- Primary Particle Storage ---
        // A reference to a block of GPU memory that holds the state of every particle.
        // 1. Stores an array of 'Particle' structs (Position + Velocity) ensuring they persist between frames.
        // 2. Acts as the shared "Source of Truth":
        //    - The Compute Shader reads current positions/velocities, calculates physics, and writes NEW values back here.
        //    - The Render Shader reads those updated positions to draw the dots on screen.
        // 3. Without this buffer, the GPU would forget where particles are the moment a frame finishes rendering.
        var particleBuffer: MTLBuffer!
        
        // --- Dynamic Line Geometry Buffer ---
        // Serves as a massive, pre-allocated 'scratchpad' for the Compute Shader to write line data into.
        // 1. Unlike the particle buffer (which updates), this buffer is completely rewritten every frame
        //    with new connections based on the current proximity of particles.
        // 2. It stores pairs of vertices (Start Point + End Point) along with their opacity, essentially
        //    generating the 3D mesh for the web/plexus effect on the fly.
        // 3. By acting as a shared resource, it allows the Compute Shader to procedurally generate geometry
        //    that the Render Shader can immediately draw, without the CPU ever needing to calculate a triangle.
        var lineBuffer: MTLBuffer!
        
        // --- Indirect Draw Arguments Buffer ---
        // Acts as a communication bridge that allows the Compute Shader to dictate drawing instructions to the Render Shader.
        // 1. Since line creation happens entirely on the GPU, the CPU has no idea how many lines exist
        //    in any given frame (it varies dynamically based on particle proximity).
        // 2. The Compute Shader atomically counts every valid connection and writes that final total
        //    (the vertex count) directly into this buffer.
        // 3. When the Render Encoder runs, it reads this buffer to know exactly how many vertices to draw,
        //    enabling a fully GPU-driven pipeline without needing slow CPU synchronization to check the count.
        var indirectBuffer: MTLBuffer!
        
        var particleCount: Int = 800
        var time: Float = 0
        
        struct Particle {
            var position: SIMD3<Float>
            var velocity: SIMD3<Float>
            var padding: Float = 0
        }
        
        struct PlexusParams {
            var linesColor: SIMD4<Float>
            var particlesColor: SIMD4<Float>
            var particlesSpeed: Float
        }
        
        struct Uniforms {
            var model: matrix_float4x4
            var view: matrix_float4x4
            var projection: matrix_float4x4
        }
        
        override init() {
            
            super.init()
            device = MTLCreateSystemDefaultDevice()
            queue = device.makeCommandQueue()
            
            setupPipelines()
            setupBuffers()
        }
        
        // --- GPU Pipeline Initialization & Compilation ---
        // The setup phase that "builds the tools" the GPU will use for the duration of the app.
        // 1. Library Access: It reaches into the app bundle to find the compiled .metal file,
        //    locating the specific shader functions (kernels and vertex/fragment pairs) by name.
        // 2. State Creation (Compilation): It converts those raw shader functions into "Pipeline State Objects" (PSOs).
        //    This is an expensive process where the driver optimizes the code for the specific GPU hardware,
        //    which is why we do it only once at startup.
        // 3. Hardware Configuration: It defines the fixed-function settings that shaders can't control directly,
        //    such as enabling Additive Blending (to make overlapping lines glow) and defining the
        //    pixel format (BGRA8) so the GPU knows how to write colors to the screen.
        func setupPipelines() {
            
            // --- Load Metal Shader Library ---
            // Attempts to load the default library, which acts as the master repository for all compiled GPU code.
            // 1. "The Catalog": It scans your app bundle for any files ending in '.metal' that were compiled
            //    by Xcode and packages them into a single accessible object.
            // 2. Function Lookup Source: This 'lib' object is the only way to retrieve the specific
            //    shader functions (like "plexus_compute_optimized") needed to build the pipeline states.
            // 3. Safety Check: If this fails, it usually means the Metal files weren't added to the
            //    Build Phases correctly, making it impossible to run any GPU logic.
            guard let lib = device.makeDefaultLibrary() else {
                print("Error: Could not find Metal Library")
                return
            }
            
            // --- Retrieve Compute Kernel Function ---
            // Extracts the specific entry point for the physics simulation from the loaded shader library.
            // 1. Function Lookup: It searches the Metal library for a function strictly named "plexus_compute_optimized".
            //    This string acts as the unique key; if it doesn't match the 'kernel void ...' definition in your .metal file exactly, lookup fails.
            // 2. Blueprint Retrieval: The returned 'kernel' object represents the raw source code logic. It is the
            //    fundamental blueprint that the device needs to compile into an executable state (PSO).
            // 3. Hard Crash Validation: Using 'fatalError' here is intentional. If the shader is missing (due to a typo or
            //    compilation error), the app cannot function, so we halt immediately to make debugging the typo obvious.
            guard let kernel = lib.makeFunction(name: "plexus_compute_optimized") else { fatalError("Func 'plexus_compute' not found") }
            
            // --- Compile Compute Pipeline State (PSO) ---
            // Transforms the raw 'kernel' function logic into a fully optimized, executable GPU object.
            // 1. Just-In-Time Compilation: This is where the heavy lifting happens. The Metal driver takes the generic
            //    shader bytecode and compiles it into specific machine code for the exact GPU chip in this device (e.g., A16 Bionic).
            // 2. Optimization Pass: During creation, the driver analyzes the code to minimize register usage and optimize
            //    memory access patterns (like the 'threadgroup' tiling logic), locking these decisions into the immutable 'computeState'.
            // 3. One-Time Cost: Because this compilation is computationally expensive, we do it strictly here in 'setupPipelines'
            //    so that the frame loop can simply reuse this pre-baked state without stalling.
            computeState = try! device.makeComputePipelineState(function: kernel)
            
            // --- Render Pipeline Configuration Blueprint ---
            // A lightweight, transient object used to configure the visual settings of a rendering pass.
            // 1. The Recipe: It acts as a mutable definition object where we specify exactly how drawing should behave
            //    (e.g., "Use this vertex shader," "Blend colors like this," "Expect this pixel format").
            // 2. Mutable vs. Immutable: While this descriptor can be changed freely, the final 'PipelineState'
            //    created from it is immutable. We use this descriptor to bake the final hard-coded GPU state.
            // 3. One Object, Multiple States: We often reuse a single descriptor instance, changing one or two properties
            //    (like swapping the vertex function) to create different pipeline states (like 'renderLineState' vs 'renderDotState').
            let desc = MTLRenderPipelineDescriptor()
            
            // --- Define Output Color Format ---
            // Tells the pipeline exactly how the memory of the destination texture is organized.
            // 1. Compatibility Contract: This must match the 'colorPixelFormat' of the MTKView exactly.
            //    If the pipeline expects Blue-Green-Red (BGRA) and the view provides Red-Green-Blue (RGBA), the colors will be swapped or the app will crash.
            // 2. BGRA8Unorm Details:
            //    - BGRA: Byte order is Blue, Green, Red, Alpha.
            //    - 8: Each channel gets 8 bits (values 0-255).
            //    - Unorm: Values are "Normalized" to a 0.0 - 1.0 float range in the shader.
            // 3. This format is the hardware-native standard for iOS/macOS screens, ensuring the fastest possible display performance.
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            
            // --- Activate Color Mixing (Blending) ---
            // Flips the switch on the GPU's output stage to enable transparency handling.
            // 1. Overwrite vs. Mix: By default (false), the GPU simply replaces the old pixel color with the new one.
            //    Setting this to 'true' forces the GPU to read the existing color first, mathematically combine it
            //    with the new color, and then write the result back.
            // 2. Essential for 'Glow': In this plexus effect, lines and dots often overlap. Blending allows them
            //    to visually stack on top of each other, creating brighter intensities where many connections meet.
            // 3. Performance Cost: It introduces a "Read-Modify-Write" operation for every pixel, which is slightly
            //    more expensive than opaque rendering but strictly necessary for glass/light effects.
            desc.colorAttachments[0].isBlendingEnabled = true
            
            // --- Set Blending Equation (Additive) ---
            // Determines the mathematical formula used to combine the new pixel color with the one already on screen.
            // 1. Light Accumulation: By selecting '.add', we tell the GPU to sum the color values together
            //    (Result = Source + Destination). This simulates how light works in the real world.
            // 2. The "Glow" Effect: This is the key setting that makes the plexus effect look like "energy."
            //    Where multiple transparent lines cross, their brightness adds up, creating intense white hotspots
            //    instead of a flat, muddy mix.
            // 3. No Darkening: Unlike "Alpha Blending" (which interpolates), this mode ensures that drawing
            //    something new never darkens the image; it can only maintain brightness or make it brighter.
            desc.colorAttachments[0].rgbBlendOperation = .add

            // --- Set Alpha Blending Equation (Transparency Accumulation) ---
            // Determines how the transparency (Alpha) values of overlapping pixels are combined.
            // 1. The Accumulation Logic:
            //    - By setting this to `.add`, we tell the GPU to sum the alpha values based on the
            //      factors we defined (SourceAlpha and DestinationAlpha).
            // 2. Solving the "Bright Background" Conflict:
            //    - In your previous "Additive" setup, the GPU only added RGB light, which failed on white.
            //    - This specific operation ensures that the final transparency of the pixel is calculated
            //      mathematically, allowing the lines to "composite" or "layer" correctly over the
            //      background instead of just washing out.
            // 3. Layering Effect:
            //    - This is critical for the "Plexus" look on light backgrounds.
            //    - It allows multiple semi-transparent lines to stack their "darkness" or "color"
            //      cleanly, ensuring that even on a pure white background, the intersections
            //      look dense and defined rather than disappearing.
            desc.colorAttachments[0].alphaBlendOperation = .add

            // --- Configure Source Color Weighting ---
            // Determines how much of the new color (the 'Source') contributes to the final pixel calculation.
            // 1. The Math: It multiplies the incoming RGB color values by their own Alpha value (.sourceAlpha).
            //    (Contribution = ShaderColor.RGB * ShaderColor.Alpha).
            // 2. Intensity Control: This ensures that the Alpha calculated in the shader actually controls visibility.
            //    If the shader outputs a line with 0.1 Alpha, this setting reduces its color intensity to 10%
            //    before adding it to the screen.
            // 3. Essential for Fading: Without this (or if set to .one), a faint line would be added with full
            //    brightness regardless of its alpha, breaking the "distance fade" effect entirely.
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            
            // --- Configure Background Preservation ---
            // Determines how much of the existing screen color (the 'Destination') is kept when drawing on top.
            // 1. The Math: It multiplies the background color by the inverse of the new alpha (1.0 - NewAlpha).
            //    (Retention = BackgroundColor * (1.0 - LineOpacity)).
            // 2. Standard Transparency: Combined with the source settings, this creates "Normal" alpha blending.
            //    If a line is 50% opaque, we keep 50% of the background color behind it. If it's 100% opaque,
            //    the background is completely obscured.
            // 3. Occlusion vs. Glow: Unlike pure additive blending (which keeps the background at 100%), this setting
            //    allows dense particles to actually block what's behind them, preventing the scene from
            //    becoming a blown-out white mess when many layers overlap.
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            
            // --- Set Source Alpha Weighting (Transparency Contribution) ---
            // Determines how much the alpha value of the NEW incoming pixel (the source)
            // contributes to the final transparency calculation.
            // 1. The Multiplier:
            //    - By selecting `.one`, we tell the GPU: "Take 100% of the alpha value coming
            //      out of the fragment shader and use it exactly as is."
            // 2. The Logic:
            //    - In standard alpha blending, the formula for the final alpha is usually:
            //      (SourceAlpha * SourceAlphaFactor) + (DestAlpha * DestAlphaFactor).
            //    - Setting this factor to `.one` keeps the math simple and predictable for
            //      stacking semi-transparent lines.
            // 3. Ensuring "Amazing" Visuals:
            //    - This ensures that if your shader calculates a line with 0.5 transparency,
            //      it enters the blending equation as a full 0.5.
            //    - When combined with `.oneMinusSourceAlpha` for the destination, this allows
            //      the lines to cleanly "overwrite" or "mix" with whatever is behind them,
            //      whether that background is bright white or dark black.
            desc.colorAttachments[0].sourceAlphaBlendFactor = .one
            
            // --- Set Destination Alpha Weighting (Background Retention) ---
            // Determines how much of the background's existing transparency is kept
            // when a new pixel is drawn on top.
            // 1. The Inverse Logic (1 - SourceAlpha):
            //    - This is the "Occlusion" factor. If your new line is 70% opaque (0.7),
            //      this factor tells the GPU to keep only 30% (1.0 - 0.7) of the
            //      background's alpha.
            // 2. Smooth Compositing:
            //    - This setting is the final piece of the puzzle for making the plexus
            //      look "amazing" on both light and dark backgrounds.
            //    - It prevents the alpha channel from "blowing out" (becoming solid 1.0
            //      too quickly) when many semi-transparent lines overlap.
            // 3. Mathematical Balance:
            //    - By using `.oneMinusSourceAlpha`, you create a perfect linear
            //      interpolation (Lerp) between the new pixel and the background.
            //    - This ensures that as lines fade out due to distance (Z-depth),
            //      they disappear into the background color smoothly rather than
            //      leaving "ghostly" artifacts or hard edges.
            desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            
            // --- Retrieve Render Shader Functions ---
            // Fetches the two critical halves of the graphics pipeline from the library.
            // 1. The Vertex Function ('line_vertex'): Responsible for geometry. It takes the raw data from 'lineBuffer'
            //    and calculates the exact screen position of every line segment.
            // 2. The Fragment Function ('plexus_fragment'): Responsible for coloring. It determines the pixel color
            //    and alpha transparency for the pixels strictly inside those lines.
            // 3. Mandatory Pairing: A Render Pipeline generally requires both to function. If either name is misspelled
            //    or missing from the Metal file, the pipeline cannot be built, so we crash immediately to flag the error.
            guard let vertFunc = lib.makeFunction(name: "line_vertex"),
                  let fragFunc = lib.makeFunction(name: "plexus_fragment") else { fatalError("Shader functions not found") }
            
            // --- Assign Geometric Processing Stage ---
            // Plugs the 'line_vertex' function into the "Vertex Stage" slot of the pipeline descriptor.
            // 1. The "Where" Logic: This tells the GPU exactly which code to execute for every single vertex it draws.
            //    Its primary job is coordinate transformation—taking 3D world points and flattening them onto your 2D screen.
            // 2. Programmable Core: Unlike the fixed hardware stages (like the rasterizer), this is your custom code running.
            //    It allows us to apply the Model-View-Projection matrices to manipulate the 3D scene (rotation, perspective).
            // 3. The First Step: This is the entry point of the rendering pipeline. Data flows from your buffers
            //    straight into this function before it can ever become a pixel.
            desc.vertexFunction = vertFunc
            
            // --- Assign Pixel Processing Stage ---
            // Plugs the 'plexus_fragment' function into the "Fragment Stage" slot of the pipeline descriptor.
            // 1. The "Painter" Logic: While the Vertex function determines *where* geometry is on screen,
            //    this function determines *what color* it is. It executes for every single pixel covered by the lines.
            // 2. Procedural Visuals: In this specific shader, this stage creates the visual style mathematically
            //    (like calculating the soft transparency fade) rather than just pasting an image texture.
            // 3. The Final Gatekeeper: This is the last programmable step before a pixel is written to memory.
            //    Whatever RGBA value this function returns is what gets handed off to the Blending Stage defined above.
            desc.fragmentFunction = fragFunc
            
            // --- Bake Line Rendering Pipeline (PSO) ---
            // Compiles the mutable 'descriptor' blueprint into a fixed, immutable GPU state object.
            // 1. The Validation Pass: The driver checks all connections (Vertex -> Fragment) and pixel formats to ensure
            //    they are legally compatible. If the shader outputs a Float4 but the view expects an Integer, it fails here.
            // 2. Hardware Optimization: Similar to the Compute PSO, the driver generates the final microcode for the
            //    rendering hardware (Rasterizer, Blender, Depth Stencil) specific to drawing these semi-transparent lines.
            // 3. Immutable Result: Once created, 'renderLineState' cannot be changed. To change blending or shaders later,
            //    you would need to configure a new descriptor and create a completely new state object.
            renderLineState = try! device.makeRenderPipelineState(descriptor: desc)
            
            // --- Retrieve Dot Geometry Shader ---
            // Fetches the specific vertex processing logic for the particles from the library.
            // 1. Specialized Logic: Unlike the line shader (which handles simple endpoints), this 'particle_vertex'
            //    function is designed to render 'Point Primitives'. It doesn't just place a dot; it tells the GPU
            //    how large the point should be (via [[point_size]]).
            // 2. The Setup: This function is the critical first half of the "Dot Pipeline". It grabs a particle's
            //    3D position from the buffer and projects it onto the 2D screen, preparing it for the fragment shader.
            // 3. Typo Safety: Just like the others, this ensures that if you renamed the function in the .metal file
            //    but forgot to update the Swift code, the app will crash instantly with a clear error message.
            guard let dotVertFunc = lib.makeFunction(name: "particle_vertex") else { fatalError("Shader 'particle_vertex' not found") }
            
            // --- Swap Geometry Logic (Pipeline Reuse) ---
            // Reconfigures the existing descriptor to prepare for building the second pipeline (the dots).
            // 1. Efficient Recycling: Instead of creating a brand new descriptor and re-typing all the blending/pixel
            //    settings, we simply reuse the 'desc' object. We want the dots to have the exact same "glow"
            //    and color behavior as the lines, so we keep those settings.
            // 2. The Switch: We overwrite the previous 'line_vertex' function with 'dotVertFunc'.
            //    This changes the GPU's geometric instruction from "draw a line between two points" to
            //    "draw a single point at this location."
            // 3. Point Primitive Support: This specific function ('particle_vertex') is written to handle
            //    point sprites, calculating the screen size of the dot based on distance, which the line shader didn't do.
            desc.vertexFunction = dotVertFunc
            
            // --- Consolidate Visual Style (Shader Reuse) ---
            // Explicitly assigns the same 'plexus_fragment' shader used for lines to the dots.
            // 1. Visual Consistency: We want the particles to look exactly like the connections—same glow,
            //    same softness, same color calculation. By reusing the function, we ensure they match perfectly.
            // 2. Geometry vs. Material: We effectively changed the "Shape" (Vertex Function changed from line to dot)
            //    while keeping the "Paint" (Fragment Function) the same.
            // 3. Shared Logic: This shader likely uses generic texture coordinates or distance calculations
            //    that work equally well for shading a thick line segment or a round point sprite.
            desc.fragmentFunction = fragFunc
            
            // --- Bake Dot Rendering Pipeline (PSO) ---
            // Compiles the second, separate graphics state needed for this effect.
            // 1. Snapshotting the State: Even though we reused the 'desc' object, calling 'makeRenderPipelineState'
            //    creates a completely new, independent object. It captures the descriptor's settings *at this exact moment*.
            // 2. Why Two States?: We now have two distinct tools in our toolbox:
            //    - 'renderLineState': Knows how to draw connecting lines.
            //    - 'renderDotState': Knows how to draw point sprites (circles).
            // 3. Runtime Efficiency: We build both now so that during the draw loop, we can instantly switch between
            //    them (like a painter swapping brushes) without asking the GPU to recompile anything.
            renderDotState = try! device.makeRenderPipelineState(descriptor: desc)
        }
        
        // --- GPU Memory Allocation Hub ---
        // The dedicated function responsible for reserving raw space in the GPU's memory (VRAM).
        // 1. One-Time Setup: Allocating memory (malloc) is slow. We do this strictly once during startup
        //    to ensure the app runs smoothly at 60/120 FPS without stuttering.
        // 2. The "Storage Locker": We calculate exactly how many bytes we need for every particle,
        //    every potential line, and every global setting, and ask the 'device' to reserve that space now.
        // 3. Data Initialization: This is often where we also fill the 'particleBuffer' with its
        //    initial random positions, seeding the simulation before the first frame is ever drawn.
        func setupBuffers() {
            // --- Temporary CPU Storage ---
            // A standard Swift array used to generate the initial "seed" data for the simulation.
            // 1. The Staging Area: We cannot write directly to GPU memory comfortably. Instead, we create
            //    this CPU array to mathematically calculate the starting position and velocity of every dot.
            // 2. Transient Lifecycle: This array is only needed for setup. Once we fill it with data and copy
            //    that bytes into the 'particleBuffer' (GPU VRAM), this array is no longer used by the simulation.
            //    (The GPU takes over updating the positions from that point on).
            // 3. Structure Mapping: It holds 'Particle' structs, which must exactly match the memory layout
            //    defined in the C++ Metal shader code (padding, alignment, types) for the transfer to work.
            var particles: [Particle] = []
            
            // --- Population Loop ---
            // Initiates the iteration cycle to generate the initial state for every single particle.
            // 1. The "Big Bang": This loop runs exactly 'particleCount' times (e.g., 4000 times).
            //    Inside the curly braces, we will calculate the random starting position and velocity for one dot.
            // 2. The Wildcard (_): We use the underscore because the specific index (0, 1, 2...) doesn't matter
            //    for random generation. We don't care "which" particle this is, only that we need to create one.
            // 3. CPU Setup Cost: This runs on the main thread (CPU). While 4000 iterations is fast for a modern CPU,
            //    this is why we do it in 'setupBuffers' and not inside the 'draw' loop.
            for _ in 0..<particleCount {
                
                // --- Spherical Sampling (Polar Cosine) ---
                // Selects a random vertical slice of the sphere for this particle's starting position.
                // 1. Why Cosine?: We don't pick the angle (Theta) directly. If we picked a random angle between 0 and 180 degrees,
                //    points would bunch up at the poles (like longitude lines on a globe).
                // 2. Uniform Distribution: By picking the *Cosine* of the angle randomly between -1 and 1, we ensure
                //    that particles are spread evenly across the sphere's surface area, avoiding dense clusters at the top and bottom.
                // 3. The Range:
                //    - 1.0 = The North Pole (Top).
                //    - 0.0 = The Equator.
                //    - -1.0 = The South Pole (Bottom).
                let cosTheta = Float.random(in: -1.0...1.0)
                
                // --- Deriving Horizontal Radius ---
                // Calculates the Sine of the polar angle using the fundamental trigonometric identity: sin² + cos² = 1.
                // 1. The Math: Rearranging the identity gives us sin = sqrt(1 - cos²). Since we already picked
                //    'cosTheta' randomly, we can find 'sinTheta' purely mathematically without needing expensive inverse trig functions (acos).
                // 2. The Geometry: If 'cosTheta' represents the vertical height (Y-axis) of the point on the sphere,
                //    'sinTheta' represents how far away that point is from the central vertical axis (the horizontal radius).
                // 3. The Result:
                //    - At the poles (cosTheta = 1 or -1), sinTheta becomes 0 (radius is zero, a single point).
                //    - At the equator (cosTheta = 0), sinTheta becomes 1 (radius is maximum).
                let sinTheta = sqrt(1.0 - cosTheta * cosTheta)
                
                // --- Spherical Sampling (Azimuthal Angle) ---
                // Selects a random angle around the sphere's vertical axis (the "Longitude").
                // 1. The Range: 0 to 2π (approx 6.28) represents a full 360-degree circle in radians.
                //    This ensures the particle can appear on any side of the sphere (front, back, left, right).
                // 2. Uniformity: Unlike the vertical angle (which needed the cosine trick), the horizontal angle
                //    can be chosen linearly. Every "slice" of the sphere is a circle, and every direction on that circle is equally likely.
                // 3. Coordinate System: This 'phi' value will be used with 'sinTheta' to calculate the
                //    X and Z coordinates, wrapping the point around the central axis.
                let phi = Float.random(in: 0.0...(2 * Float.pi))
                
                // --- Set Sphere Radius ---
                // Defines the constant size of the virtual sphere on which all particles will be initially placed.
                // 1. The Multiplier: This value scales the unit circle calculations (which produce a radius of 1.0).
                //    Every coordinate (X, Y, Z) calculated below will be multiplied by this number.
                // 2. Visual Impact:
                //    - 1.5: The sphere will be 3 units wide (1.5 * 2) in world space.
                //    - Larger numbers push particles further apart; smaller numbers cluster them tightly.
                // 3. Constant Surface: Because 'r' is hardcoded here, all particles start exactly on the "shell"
                //    of this sphere. Later, the simulation code might move them inward or outward.
                let r: Float = 1.5
                
                // --- Calculate X Coordinate (Spherical to Cartesian) ---
                // Converts the polar angles back into a linear X position for the 3D world.
                // 1. The Horizontal Radius: 'r * sinTheta' calculates how far the point is from the central Y-axis.
                //    (e.g., At the equator, this is 1.5. At the poles, it is 0).
                // 2. The Projection: We multiply that horizontal distance by 'cos(phi)'.
                //    This projects the point onto the X-axis based on its rotation around the center.
                // 3. The Logic:
                //    - If phi is 0 (facing right), X gets the full radius value.
                //    - If phi is 90° (facing forward), cos(90) is 0, so X becomes 0.
                let x = r * sinTheta * cos(phi)
                
                // --- Calculate Y Coordinate (Spherical to Cartesian) ---
                // Converts the polar angles into the second linear coordinate for the 3D world.
                // 1. The Geometry: Just like X, this depends on the "Horizontal Radius" (r * sinTheta).
                //    This represents how far the point is from the vertical center axis.
                // 2. The Projection: We multiply by 'sin(phi)' instead of 'cos(phi)'.
                //    Since X used Cosine and Y uses Sine, they work together to plot the point on a circle
                //    around the central axis (Fundamental Math: cos² + sin² = 1).
                // 3. Coordinate System Note: In this specific math formula, X and Y form the "horizontal" plane
                //    (like the ground), implying that the next coordinate (Z) will likely represent the "Height" (Up/Down),
                //    which is a common convention in math and tools like Blender (Z-up), though Metal itself often uses Y-up.
                let y = r * sinTheta * sin(phi)
                
                // --- Calculate Z Coordinate (Vertical/Depth) ---
                // Determines the position along the polar axis (the axis of symmetry).
                // 1. The Math: This is the simplest projection. Since 'cosTheta' is the cosine of the angle
                //    from the pole, multiplying it by the radius 'r' gives the direct distance along that axis.
                //    (Distance = Radius * cos(Angle)).
                // 2. The Pole Position:
                //    - If cosTheta is 1.0 (Angle 0°), z = 1.5 (North Pole).
                //    - If cosTheta is 0.0 (Angle 90°), z = 0.0 (Equator).
                //    - If cosTheta is -1.0 (Angle 180°), z = -1.5 (South Pole).
                // 3. Orientation Note: In this specific formula (Standard Math), Z is treated as the "Up" axis.
                //    However, Metal's default coordinate system usually treats Y as "Up" and Z as "Depth" (into the screen).
                //    This means your sphere's "North Pole" might be pointing towards the camera rather than the top of the screen
                //    unless you rotate it later.
                let z = r * cosTheta
                
                // --- Define Velocity Limit (Speed Cap) ---
                // Sets the maximum speed at which a particle can drift in any direction.
                // 1. The Magnitude: 0.005 is a very small number relative to the sphere's radius (1.5).
                //    This ensures the particles move slowly and subtly, creating a "floating" or "breathing" effect
                //    rather than flying off the screen chaotically.
                // 2. The Random Range: This value will likely be used to generate a random velocity
                //    between -0.005 and +0.005 for each axis (X, Y, Z).
                // 3. Tuning Knob:
                //    - Increase to 0.05: Particles will buzz around angrily (high energy).
                //    - Decrease to 0.0005: The structure will look almost frozen/static.
                let vRange: Float = 0.005
                
                // --- Initialize X-Velocity (Drift) ---
                // Assigns a random speed and direction along the X-axis for this specific particle.
                // 1. The Range: By using '-vRange...vRange', we allow the particle to move either Left (negative)
                //    or Right (positive).
                // 2. The Speed: The value will be somewhere between -0.005 and 0.005.
                //    - 0.005: Maximum speed to the right.
                //    - 0.0: Stationary on the X-axis.
                // 3. Chaos Factor: Because this is random for *every* particle, the sphere won't move as a solid block.
                //    Instead, the dots will slowly drift apart from each other, expanding the cloud over time.
                let vx = Float.random(in: -vRange...vRange)
                
                // --- Initialize Y-Velocity (Vertical Drift) ---
                // Assigns a random speed and direction along the Y-axis (Up/Down).
                // 1. The Direction:
                //    - Positive values: The particle will drift Upwards.
                //    - Negative values: The particle will drift Downwards.
                // 2. The Independence: Since this is random for every particle, it prevents them from moving
                //    in unison. Some will rise while neighbors fall, creating internal turbulence within the sphere.
                // 3. Combined Motion: When combined with 'vx' (and soon 'vz'), this creates a full 3D vector
                //    that determines the exact path the particle takes through space.
                let vy = Float.random(in: -vRange...vRange)
                
                // --- Initialize Z-Velocity (Depth Drift) ---
                // Assigns a random speed and direction along the Z-axis (Forward/Backward).
                // 1. The Volume Creator: This is the specific line that makes the simulation "Volumetric."
                //    - Without 'vz', your particles would only move on the X and Y axes, creating a flat,
                //      expanding disk (like a pancake).
                //    - With 'vz', they move in depth, creating a true expanding sphere (like a ball).
                // 2. The Direction:
                //    - Negative (-): Moves the particle closer to the camera/viewer (out of the screen).
                //    - Positive (+): Moves the particle further away into the background (into the screen).
                // 3. Randomness: Just like X and Y, the range is centered on 0. This ensures the
                //    cloud expands evenly in all directions, maintaining its center of gravity.
                let vz = Float.random(in: -vRange...vRange)
                
                // --- Pack and Store the Particle ---
                // Takes the loose variables we just calculated and packages them into a structured object.
                // 1. SIMD3 (Single Instruction, Multiple Data):
                //    - We don't pass 'x', 'y', and 'z' as separate numbers. We pack them into a `SIMD3<Float>` vector.
                //    - This is the native language of the GPU. It allows the processor to do math on all three numbers
                //      (x, y, z) at the exact same time, rather than one by one.
                // 2. The Struct Contract: We are creating a `Particle` struct. This Swift struct must match the
                //    C++ struct in your Metal shader *exactly* (byte-for-byte).
                //    - Swift:  `struct Particle { var position: SIMD3<Float>; var velocity: SIMD3<Float> }`
                //    - Metal:  `struct Particle { float3 position; float3 velocity; };`
                // 3. Staging: We append this finished particle to our temporary CPU array. Once the loop finishes,
                //    we will copy this entire list into the GPU buffer in one go.
                particles.append(Particle(position: SIMD3(x,y,z), velocity: SIMD3(vx,vy,vz)))
            }
            
            // --- Commit Data to GPU Memory (The Upload) ---
            // Creates the actual Metal buffer and fills it with our initial particle data in one step.
            // 1. The Handoff: Up until now, the particles existed only in the CPU's RAM (in the 'particles' array).
            //    This line allocates space accessible by the GPU and instantly copies all our data there.
            // 2. The Size Calculation: The GPU needs to know exactly how many bytes to reserve.
            //    - 'particles.count': Total number of dots (e.g., 4000).
            //    - 'stride': The size of one 'Particle' struct in bytes (including any padding for memory alignment).
            //    - Total = 4000 * Stride.
            // 3. Stride vs. Size: We use '.stride' instead of '.size' because in C++/Metal, structs sometimes have
            //    invisible "gap" bytes between them to ensure they align perfectly with the processor's memory lanes.
            //    Using '.size' would ignore these gaps, causing the GPU to read "misaligned" garbled data.
            particleBuffer = device.makeBuffer(bytes: particles, length: particles.count * MemoryLayout<Particle>.stride, options: [])
            
            // --- Reserve Dynamic Line Memory ---
            // Allocates a massive empty buffer to hold the connecting lines generated each frame.
            // 1. The "Empty Bucket": Unlike 'particleBuffer' (which we filled immediately), this buffer starts empty.
            //    It is a scratchpad. Every frame, our Compute Shader will check distances and write new data
            //    into this buffer saying, "Draw a line from Point A to Point B."
            // 2. The Hard Limit (150,000): This is a safety cap. With 4,000 particles, the theoretical maximum number of lines
            //    is nearly 8 million (N * N / 2). That would crash the GPU. We limit the memory to hold
            //    only the closest 150,000 connections (or vertices) to keep performance high.
            // 3. The Format: We use `SIMD4<Float>` (4 floats = 16 bytes) per vertex.
            //    This likely holds the Position (XYZ) and perhaps a signal/padding value (W) for the shader.
            lineBuffer = device.makeBuffer(length: 150000 * MemoryLayout<SIMD4<Float>>.stride, options: [])
            
            // --- Create Indirect Command Buffer (The "Envelope") ---
            // Allocates a tiny buffer that holds the instructions for the GPU on "how many things to draw."
            // 1. The Problem: The number of lines changes every frame (dynamic connections). The CPU is blind to this;
            //    it doesn't know if the GPU found 50 connections or 5,000. It can't tell the draw command "Draw X lines."
            // 2. The Solution (Indirect Drawing): Instead of telling the GPU "Draw 500 lines," the CPU says:
            //    "Go look in *this buffer* to find out how many lines to draw."
            // 3. The Workflow:
            //    - Step A (CPU): Resets the count to 0 (requires .storageModeShared).
            //    - Step B (Compute Shader): Calculates lines and writes the final count into this buffer.
            //    - Step C (Render Pipeline): Reads this buffer to execute the exact number of draw calls needed.
            indirectBuffer = device.makeBuffer(length: MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride, options: .storageModeShared)
        }
        
        func draw(in view: MTKView) {
            // --- Acquire Frame Resources (The Gatekeeper) ---
            // Attempts to grab the essential resources needed to draw a single frame to the screen.
            // 1. The Safety Check: This `guard` statement is crucial. If the app is in the background,
            //    the screen is locked, or the window is being resized, the system might not have a "piece of paper"
            //    ready for us to draw on. If we proceeded without checking, the app would crash immediately.
            // 2. 'currentDrawable' (The Canvas):
            //    - This asks the Metal Layer (CAMetalLayer) for the next available texture in the "Swap Chain".
            //    - Think of it as a flip-book: The screen is showing Page 1. We ask for Page 2 so we can start drawing
            //      the next frame while the user is still looking at Page 1.
            // 3. 'currentRenderPassDescriptor' (The Instructions):
            //    - This object, automatically created by MTKView, tells the GPU *how* to prepare that canvas.
            //    - It contains the "Load Action" (e.g., "Clear the screen to black before drawing") and the
            //      "Store Action" (e.g., "Save the drawing to memory when finished so it can be displayed").
            guard let drawable = view.currentDrawable,
                  let desc = view.currentRenderPassDescriptor else { return }
            
            var params = PlexusParams(
                linesColor: linesColor,
                particlesColor: particlesColor,
                particlesSpeed: particlesSpeed
            )
            
            // --- Advance the Global Clock ---
            // Increments the master timer that drives all automatic animation in the scene.
            // 1. The Pulse: This variable is sent to the GPU every frame. The shaders use it to calculate
            //    movement that changes over time, such as the rotation of the sphere or the pulsing of the dots.
            // 2. Speed Control: The increment (0.002) determines how fast time flows in your simulation.
            //    - Larger number (e.g., 0.05) = Fast, frantic motion.
            //    - Smaller number (e.g., 0.0001) = Slow, barely noticeable drift.
            // 3. Math Input: Inside the shader, this is often fed into trig functions like 'sin(time)' or 'cos(time)'
            //    to create smooth, repeating loops (oscillations) rather than linear movement.
            time += rotatingSpeed
            
            // --- Create the Instruction List (Command Buffer) ---
            // Asks the Command Queue for a new, empty container to hold all our GPU commands for this frame.
            // 1. The Analogy:
            //    - The GPU is a chef.
            //    - The `queue` is the restaurant's order wheel.
            //    - The `cb` (Command Buffer) is a single order ticket.
            // 2. The Process: We don't send commands (draw, compute, clear) one by one. That's too slow.
            //    Instead, we write *all* the commands for the entire frame onto this one ticket (`cb`)
            //    and then hand the whole ticket to the GPU at the end (`cb.commit()`).
            // 3. Thread Safety: This method is thread-safe and very cheap to call. We create a fresh one
            //    every single frame to keep the GPU busy without waiting.
            guard let cb = queue.makeCommandBuffer() else { return }
            
            // --- Configure the GPU's "Draw Ticket" ---
            // Manually writes the initial values into the Indirect Command Buffer structure.
            // 1. The Context: This buffer acts as a shared piece of paper between the CPU and GPU.
            //    Later, the Render Command Encoder will read this paper to know what to draw.
            //    But first, the CPU must fill in the default values.
            // 2. vertexCount = 0 (The Dynamic Counter):
            //    - CRITICAL: We set this to 0 because the Compute Shader (running next) acts as a "counter."
            //    - As the shader finds valid connections between particles, it will atomically add to this number.
            //    - If we didn't reset it here, the count would keep growing forever (Frame 1: 100 lines, Frame 2: 200 lines...),
            //      eventually crashing the GPU.
            // 3. instanceCount = 1 (The Multiplier):
            //    - Tells the GPU: "Draw this entire set of lines exactly 1 time."
            //    - If this were 0, nothing would appear on screen.
            //    - If this were 10, it would draw the same lines 10 times (useful for advanced effects like motion blur).
            // 4. vertexStart = 0 & baseInstance = 0 (The Offsets):
            //    - Boilerplate setup telling the GPU to start reading data from the very beginning of the buffer.
            let args = indirectBuffer.contents().bindMemory(to: MTLDrawPrimitivesIndirectArguments.self, capacity: 1)
            args.pointee.vertexCount = 0
            args.pointee.instanceCount = 1
            args.pointee.vertexStart = 0
            args.pointee.baseInstance = 0
            
            // --- COMPUTE PASS (Physics & Logic) ---
            // Starts the "Compute Encoder," which is used for general-purpose math on the GPU (GPGPU).
            // 1. The Distinction:
            //    - Render Encoder: Draws triangles and pixels to the screen.
            //    - Compute Encoder: Crunches numbers (physics, collisions, logic) without drawing anything.
            // 2. The Purpose Here: Before we can draw lines, we must figure out *where* they go.
            //    This encoder will record the commands to run our `compute_particles` kernel function.
            // 3. The "State Machine": Just like a Render Encoder, this object holds the state (buffers, textures, pipeline)
            //    until we call `comp.endEncoding()`.
            if let comp = cb.makeComputeCommandEncoder() {
                
                // --- Load the Shader Program ---
                // Tells the GPU exactly which kernel function to run for this compute pass.
                // 1. The "Recipe": `computeState` (MTLComputePipelineState) contains the compiled machine code
                //    for your specific Metal function (likely named "compute_particles" in your .metal file).
                // 2. The Context: The GPU is a blank slate. Without this line, it has the data (buffers)
                //    but doesn't know what math operations to perform on them.
                // 3. Performance: This object is "expensive" to create (which is why we did it once in `init`),
                //    but very cheap/fast to "set" or "bind" here inside the draw loop.
                comp.setComputePipelineState(computeState)
                
                // --- Bind Particle Data to Shader Slot 0 ---
                // Connects our CPU memory buffer (containing all particle positions/velocities) to the GPU function.
                // 1. The Bridge: This line effectively says, "Here is the data for the variable marked 'buffer(0)'
                //    inside your Metal shader code."
                // 2. The Index (0):
                //    - In Swift: `index: 0`
                //    - In Metal: `device Particle *particles [[buffer(0)]]`
                //    - These numbers MUST match. If you used `index: 1` here but `buffer(0)` in the shader,
                //      the GPU would see empty garbage data.
                // 3. The Offset (0): We start reading from the very first byte. If we wanted to skip the first
                //    100 particles for some reason, we would increase this number.
                comp.setBuffer(particleBuffer, offset: 0, index: 0)
                
                // --- Bind Line Buffer to Shader Slot 1 ---
                // Connects the large, empty memory block we reserved for lines to the GPU's second input slot.
                // 1. The Output Destination: While 'particleBuffer' (Slot 0) is for *reading* positions,
                //    this 'lineBuffer' is primarily for *writing* new geometry.
                //    The Compute Shader will calculate which particles are close, generate the line vertices,
                //    and dump them into this buffer.
                // 2. The Hardware Slot:
                //    - Swift: `index: 1`
                //    - Metal: `device float4 *lines [[buffer(1)]]`
                //    - This "Hard Link" ensures the shader writes data exactly where the Render Encoder expects to find it later.
                // 3. Dynamic Content: At this moment, the buffer contains garbage or old data.
                //    By the time this command finishes on the GPU, it will be filled with fresh line segments for the current frame.
                comp.setBuffer(lineBuffer, offset: 0, index: 1)
                
                // --- Bind Indirect Buffer to Shader Slot 2 ---
                // Connects the tiny "Draw Ticket" buffer to the Compute Shader so it can update the vertex count.
                // 1. The "Tally Counter": Inside the shader, thousands of GPU threads are running in parallel.
                //    When a thread finds a valid connection between two particles, it needs to say "I found one!"
                //    and increment the total line count.
                // 2. Atomic Operations: Because threads run simultaneously, they would race to write to this buffer,
                //    causing counting errors. By binding it here, the shader can use atomic operations (like `atomic_fetch_add`)
                //    to safely increment the `vertexCount` inside this buffer one by one.
                // 3. The Pipeline Flow:
                //    - Step A: CPU resets count to 0 (we just did this).
                //    - Step B: Compute Shader adds to the count (happening now).
                //    - Step C: Render Pass reads the final count to draw the lines (happens next).
                comp.setBuffer(indirectBuffer, offset: 0, index: 2)
                
                // --- Prepare Data for Transmission (Type Matching) ---
                // Converts the Swift integer into the strict 32-bit format required by the Metal shader.
                // 1. The Size Mismatch:
                //    - Swift `Int`: On modern iPhones/Macs, this is 64-bit (8 bytes).
                //    - Metal `uint`: This is strictly 32-bit (4 bytes).
                //    - If you sent a Swift `Int` directly, the GPU would read the first 4 bytes and likely see "0"
                //      or garbage data because the memory layout doesn't match.
                // 2. The Cast: We force the number into a `UInt32` container. This ensures that when we copy
                //    the bytes in the next step, we are copying exactly 4 bytes of data.
                // 3. The Usage: This number tells the shader the upper limit for its loops (e.g., "Stop checking after 4000 particles").
                var count = UInt32(particleCount)
                
                // --- Send Small Data Directly (The Fast Path) ---
                // Passes the particle count (4000) directly to the shader without creating a heavy buffer.
                // 1. The Optimization:
                //    - `makeBuffer` is like renting a storage unit: Good for large furniture (arrays), overkill for a single key.
                //    - `setBytes` is like handing the key directly to the person: Instant and lightweight.
                // 2. The Limit: You can only send small amounts of data this way (usually under 4KB).
                //    Perfect for single numbers like counts, time, or flags.
                // 3. The Mechanics:
                //    - `&count`: The memory address of our UInt32 variable.
                //    - `length: 4`: The size of the data (4 bytes).
                //    - `index: 3`: The slot in the shader (`constant uint &count [[buffer(3)]]`).
                comp.setBytes(&count, length: 4, index: 3)
                
                comp.setBytes(&params, length: MemoryLayout<PlexusParams>.stride, index: 4)
                
                // --- Define the Parallel Work Unit (The Team Size) ---
                // Sets the specific shape and size of the "worker teams" (Threadgroups) the GPU will form.
                // 1. The Hierarchy:
                //    - The Grid: The total job (e.g., 4000 particles).
                //    - The Threadgroup: A single team of threads (e.g., 256 threads).
                //    - The Thread: A single GPU core working on one particle.
                // 2. The Contract (256):
                //    - CRITICAL: This number MUST match the `BLOCK_SIZE` defined in your .metal shader file.
                //    - Why? If your shader optimizes performance by pre-loading 256 particles into fast "Threadgroup Memory,"
                //      but Swift sends teams of 128 or 512, the memory mapping breaks, causing crashes or graphical glitches.
                // 3. The Shape (1D): Since our particle list is just a flat array (Line 1 to Line 4000), our teams are also
                //    flat lines (Width 256, Height 1). We don't need 2D or 3D shapes here.
                let threadsPerGroup = MTLSize(width: 256, height: 1, depth: 1)
                
                // --- Calculate Total Thread Count (The "Ceiling" Rounding) ---
                // Calculates the total number of threads to launch, ensuring it's a perfect multiple of 256.
                // 1. The Problem:
                //    - The GPU launches threads in fixed blocks (Threadgroups) of 256.
                //    - We cannot launch "partial" blocks. If we have 800 particles, we can't ask for 800 threads.
                //    - We must ask for 4 full blocks (4 * 256 = 1024 threads).
                // 2. The Math Trick: `(N + M - 1) / M * M`
                //    - This is the standard programmer's trick for "Integer Ceiling Division."
                //    - Example (800 particles):
                //      (800 + 255) / 256  =  1055 / 256  =  4 (Integer division drops the remainder .12)
                //      4 * 256 = 1024.
                //    - Without this formula, `800 / 256` would be 3, giving us only 768 threads.
                //      The last 32 particles would be ignored and freeze on screen.
                // 3. The Consequence (Padding):
                //    - We are launching 1024 threads to process 800 particles.
                //    - The last 224 threads are "Padding" or "Ghost Threads."
                //    - Inside the shader, you MUST have a check: `if (id >= particleCount) return;`
                //      Otherwise, these ghost threads will try to process non-existent memory and crash the GPU.
                let gridSize = (particleCount + 256 - 1) / 256 * 256
                
                // --- Define Total Grid Dimensions (The Dispatch) ---
                // Sets the total number of threads (workers) to dispatch across the entire GPU.
                // 1. The Context: We just calculated `gridSize` (e.g., 4096) to be a multiple of our group size (256).
                //    Now we package that number into an `MTLSize` object the command encoder understands.
                // 2. The Structure (1D Grid):
                //    - `width`: The total number of items to process (4096).
                //    - `height`: 1 (Because our array is 1D).
                //    - `depth`: 1 (Because our array is 1D).
                // 3. The Execution: When we call `dispatchThreads` next, the GPU will spawn exactly this many threads.
                //    They will be broken down into groups of `threadsPerGroup` (256).
                let threadsPerGrid = MTLSize(width: gridSize, height: 1, depth: 1)
                
                // --- Schedule the Work (The "Go" Command) ---
                // Records the command to launch the massive grid of threads we just defined.
                // 1. The Execution Model:
                //    - This tells the GPU: "Here is a grid of X total threads. Break them down into
                //      teams of Y threads. Go run the shader function on all of them."
                // 2. Hardware Mapping:
                //    - The GPU takes your total count (e.g., 1024) and divides it by the group size (256).
                //    - It creates 4 "Threadgroups" and assigns them to available GPU cores (Shader Cores).
                //    - These cores run in parallel, crunching your physics math simultaneously.
                // 3. Asynchronous Nature:
                //    - CRITICAL: This line does NOT wait for the GPU to finish. It takes microseconds to run.
                //    - It simply stamps "DO THIS" onto the command buffer. The CPU immediately moves to the next line
                //      while the GPU is still getting ready to start.
                comp.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
                
                // --- Finalize Compute Commands (Seal the Envelope) ---
                // Tells the Command Buffer that we are finished adding compute instructions.
                // 1. The Boundary: In Metal, you can only have one active encoder at a time.
                //    You are like a writer who can only write in one notebook at a time.
                //    - You opened the "Physics Notebook" (Compute Encoder).
                //    - You wrote all the math instructions.
                //    - Now you MUST close it (`endEncoding`) before you can open the "Drawing Notebook" (Render Encoder).
                // 2. The Transition:
                //    - This line marks the official end of the "Simulation Phase" for this frame.
                //    - Any commands added after this line will belong to the next phase (Rendering).
                // 3. Consequence: If you forget this line, your app will crash instantly when you try to create
                //    the `renderCommandEncoder` later, with an error saying "An encoder is already active."
                comp.endEncoding()
            }
            
            // --- RENDER PASS (Drawing to Screen) ---
            // Switches the GPU from "Calculator Mode" (Compute) to "Artist Mode" (Render).
            // 1. The Context: We just finished calculating where every particle belongs (Compute).
            //    Now we need to actually paint those pixels onto the texture so the user can see them.
            // 2. The Configuration (descriptor: desc):
            //    - This object (`desc`) tells the GPU how to prepare the canvas before we start drawing.
            //    - Crucially, it contains the "Load Action": usually `MTLLoadActionClear`, which wipes
            //      the previous frame's image to a background color (black) so we don't get "ghosting" trails.
            // 3. The New Notebook: Just like we had to close the Compute Encoder, we now open a new
            //    Render Encoder (`enc`). This object will record commands like "Set Pipeline," "Set Vertex Buffer,"
            //    and "Draw Primitives."
            if let enc = cb.makeRenderCommandEncoder(descriptor: desc) {
                
                // --- Calculate Screen Aspect Ratio (The Lens Shape) ---
                // Determines the proportional relationship between the width and height of the view.
                // 1. The Problem (Distortion):
                //    - Metal's internal coordinate system (NDC) is a perfect square box (-1 to +1).
                //    - Your phone screen is a rectangle (e.g., 19.5:9).
                //    - If you draw a perfect circle in Metal, it gets stretched into an oval when displayed on the rectangular screen.
                // 2. The Fix: We calculate this ratio (Width / Height) and feed it into the Projection Matrix later.
                //    - The matrix uses this number to "squish" the scene horizontally (or vertically) just enough
                //      to counteract the screen's stretching. This ensures circles look like circles, not eggs.
                // 3. Precision: We use `.drawableSize` (actual pixels) instead of `.frame` (logical points).
                //    On Retina displays, this ensures the calculation accounts for the high pixel density.
                let aspect = Float(view.drawableSize.width / view.drawableSize.height)
                
                // --- Create the Camera Lens (Projection Matrix) ---
                // Generates the math matrix that simulates a 3D camera lens (Perspective Projection).
                // 1. The Transformation:
                //    - This matrix takes the 3D world (X, Y, Z) and flattens it onto the 2D screen.
                //    - Crucially, it divides by Z (depth), making distant objects appear smaller. This is what creates
                //      the illusion of "3D" on a flat screen.
                // 2. The Parameters:
                //    - `fovy: 65`: Field of View Y. 65 degrees is a standard "human eye" or standard lens angle.
                //      Higher = Fish-eye (wide angle). Lower = Telephoto (zoomed in).
                //    - `aspect`: The ratio we just calculated to prevent stretching.
                //    - `near: 0.1`: The "Lens Cap." Anything closer than 0.1 units is invisible (clipped).
                //    - `far: 100`: The "Horizon." Anything further than 100 units is invisible.
                let proj = Matrix.perspective(fovy: 65, aspect: aspect, near: 0.1, far: 100)
                
                // --- Position the Virtual Camera (The View Matrix) ---
                // Creates a transformation matrix that simulates placing a camera in the 3D world.
                // 1. The "World Moving" Concept:
                //    - In 3D graphics, the "camera" never actually moves. The screen is fixed at (0,0,0).
                //    - Instead, this matrix moves the *entire world* in the opposite direction.
                //    - To simulate stepping back 5 meters, we mathematically push the entire universe forward 5 meters.
                // 2. The Parameters:
                //    - `eye: [0, 0, 5.5]`: The camera is placed 5.5 units back on the Z-axis.
                //      This is our "Zoom" or distance.
                //      - Closer (e.g., 2.0) = The sphere fills the screen.
                //      - Further (e.g., 10.0) = The sphere looks like a tiny dot.
                //    - `center: [0, 0, 0]`: The focal point. The camera is locked onto the origin, where our sphere is centered.
                //    - `up: [0, 1, 0]`: Defines "Up". (0,1,0) means the Y-axis points to the sky.
                //      If you changed this to [1, 0, 0], the camera would be rolled 90 degrees on its side.
                let viewMat = Matrix.lookAt(eye: [0, 0, 5.5], center: [0, 0, 0], up: [0, 1, 0])
                
                // --- Spin the Object (The Model Matrix) ---
                // Creates a transformation matrix that rotates the sphere itself in 3D space.
                // 1. The Hierarchy:
                //    - Model Matrix: Moves/Rotates the object relative to the world (e.g., spinning the globe).
                //    - View Matrix: Moves the camera relative to the world.
                //    - Projection Matrix: Flattens the world onto the screen.
                //    - Final Position = Projection * View * Model * OriginalPosition.
                // 2. The Animation Source (`angle: time`):
                //    - Because `time` increases every frame (Line 132), the angle constantly increases.
                //    - This causes the continuous, smooth rotation you see on screen.
                // 3. The Axis (`[0, 1, 0]`):
                //    - We tell it to rotate around the Y-axis (vertical).
                //    - This creates a "Turntable" or "Globe" spin.
                //    - If we used [0, 0, 1], it would spin like a steering wheel (Z-axis).
                let model = Matrix.rotation(angle: time, axis: [0, 1, 0])
                
                // --- Package the Global Variables (The "Suitcase") ---
                // Bundles our three transformation matrices into a single struct to send to the GPU.
                // 1. The Concept of "Uniforms":
                //    - In graphics, data is either "Per-Vertex" (unique to each point, like position)
                //      or "Uniform" (the same for every single point in the draw call).
                //    - The camera angle and perspective don't change between Particle 1 and Particle 2.
                //      They are "Uniform" across the entire frame.
                // 2. The Aggregation:
                //    - Instead of sending 3 separate commands to the GPU, we pack them into this Swift struct.
                //    - This struct matches the memory layout of the `struct Uniforms` defined in your Metal shader.
                // 3. The Usage:
                //    - The Vertex Shader will receive this package.
                //    - It will multiply these matrices (Projection * View * Model) to calculate the final
                //      screen position for every single particle.
                var uniforms = Uniforms(model: model, view: viewMat, projection: proj)
                
                // --- Send Matrix Data to Vertex Shader (The "Express Delivery") ---
                // Copies the camera and rotation matrices directly into the Command Buffer for the GPU.
                // 1. The Method (`setVertexBytes`):
                //    - Unlike `setVertexBuffer` (which uses a pre-allocated memory block), this method
                //      copies the data *inline* into the command stream.
                //    - Best for: Small data (< 4KB) that changes every frame (like our rotating camera).
                //    - Avoid for: Large mesh data (use Buffers for that).
                // 2. The Size (`MemoryLayout<Uniforms>.stride`):
                //    - We send the exact size of the struct in bytes.
                //    - Why `.stride` instead of `.size`?
                //      - `.stride` includes any "padding" bytes added for memory alignment.
                //      - GPUs are very picky about alignment (e.g., SIMD types often need 16-byte alignment).
                //      - Using `.stride` ensures we send the full, aligned block of memory, preventing data corruption.
                // 3. The Address (`index: 1`):
                //    - Maps to `constant Uniforms &uniforms [[buffer(1)]]` in your Metal shader.
                enc.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
                
                enc.setVertexBytes(&params, length: MemoryLayout<PlexusParams>.stride, index: 2)
                
                // A. Draw Dots
                
                // --- Set the "Drawing Style" for Particles (The Pipeline Switch) ---
                // Tells the GPU to load the specific shader program we compiled for drawing dots.
                // 1. The "State Machine":
                //    - Metal remembers the last command you gave it.
                //    - If you draw 10 different objects, you only need to call this *once* if they all look the same.
                //    - However, since we draw dots (additive blending) and lines (maybe different blending) separately,
                //      we must explicitly switch states here.
                // 2. The Content of `renderDotState`:
                //    - It contains the compiled Vertex Shader (`vertex_main`) which positions the dots.
                //    - It contains the compiled Fragment Shader (`fragment_main`) which colors them.
                //    - It contains the Blending Rules (Additive Blending) which makes them glow.
                //    - It contains the Pixel Format (e.g., .bgra8Unorm) so the output matches the screen.
                // 3. Performance Note:
                //    - Changing state is "expensive" for the GPU (like changing tools).
                //    - That's why we group all dot drawing commands together before switching to lines.
                enc.setRenderPipelineState(renderDotState)
                
                // --- Bind Particle Data for Drawing (The "Paint Pot") ---
                // Gives the Vertex Shader access to the updated particle positions we just calculated.
                // 1. The Handoff:
                //    - Remember the Compute Shader (Step 2) that moved all the particles?
                //    - It wrote the new positions into `particleBuffer`.
                //    - Now, we hand that *exact same buffer* to the Render Encoder so it can see where to draw the dots.
                //    - This is "Zero-Copy": We don't move data around; we just point the "Artist" to the work the "Mathematician" just finished.
                // 2. The Slot (`index: 0`):
                //    - Matches `const device Particle *particles [[buffer(0)]]` in your Vertex Shader.
                //    - The vertex shader will read `particles[vertexID].position` to know where to put the dot on screen.
                // 3. The Offset (`offset: 0`):
                //    - Start reading from the first particle.
                enc.setVertexBuffer(particleBuffer, offset: 0, index: 0)
                
                // --- execute the Draw Call (The "Trigger Pull") ---
                // Tells the GPU to run the Vertex Shader loop and actually generate pixels.
                // 1. The Action:
                //    - Everything before this line was just setup (loading the gun).
                //    - This line pulls the trigger. It adds a "Draw" command to the buffer.
                // 2. The Topology (`.point`):
                //    - Defines how to interpret the data.
                //    - `.point`: Treat every vertex as a standalone dot.
                //    - `.line`: Connect Vertex 0 to 1, 2 to 3, etc.
                //    - `.triangle`: Connect 0-1-2, 3-4-5 to make solid shapes.
                // 3. The Loop (`vertexCount`):
                //    - The GPU will launch the Vertex Shader function exactly `particleCount` (e.g., 4000) times.
                //    - In the first run, the system variable `vertex_id` will be 0.
                //    - In the last run, `vertex_id` will be 3999.
                //    - The shader uses this ID to look up the specific particle in the buffer we bound at `index: 0`.
                enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: particleCount)
                
                // B. Draw Lines (Using the Indirect Buffer populated by Compute Shader)
                
                // --- Switch to Line Drawing Mode (The Tool Swap) ---
                // Reconfigures the GPU pipeline to draw connection lines instead of particle dots.
                // 1. The Necessity:
                //    - Previously, the GPU was configured with `renderDotState`, which told it how to interpret data as single points.
                //    - Now, we need to draw lines. This requires a different Vertex Shader (one that understands line segments)
                //      and potentially different color blending rules.
                // 2. The "Pipeline State Object" (PSO):
                //    - `renderLineState` is a pre-baked object containing:
                //      - The Vertex Function: Likely `vertex_lines` (which reads the index buffer we built).
                //      - The Fragment Function: `fragment_main` (colors the pixels).
                //      - The Pixel Format: Matching the screen.
                // 3. Optimization (State Batching):
                //    - Changing the pipeline state is one of the most "expensive" commands for the driver to process.
                //    - That is why we draw *all* the dots first, then switch state *once*, and then draw *all* the lines.
                //    - We never want to do: Draw Dot -> Switch -> Draw Line -> Switch -> Draw Dot. That would destroy performance.
                enc.setRenderPipelineState(renderLineState)
                
                // --- Bind Line Geometry (The Source Data) ---
                // Connects the buffer full of line segments (generated by the Compute Shader) to the Vertex Shader.
                // 1. The Data Flow (Compute -> Render):
                //    - Earlier, the Compute Shader calculated which particles were close and wrote their positions into `lineBuffer`.
                //    - Now, we are telling the Render Encoder: "Use that buffer as your vertex data."
                // 2. The Shader Slot (`index: 0`):
                //    - Matches `const device float4 *lines [[buffer(0)]]` in your `vertex_lines` shader function.
                //    - The shader will read 2 vertices for every line (Start Point, End Point).
                // 3. Dynamic Geometry:
                //    - Unlike the particles (which stay in the same buffer index), these lines are transient.
                //    - The valid lines change every frame, so this buffer content is completely different each time we draw.
                enc.setVertexBuffer(lineBuffer, offset: 0, index: 0)
                
                // --- Execute the "Blind" Draw Call (GPU-Driven Rendering) ---
                // Tells the GPU to draw the lines, but with a twist: The CPU doesn't know how many lines there are!
                // 1. The "Indirect" Concept:
                //    - Normally (Direct Drawing), the CPU tells the GPU: "Draw 500 vertices."
                //    - Here, the CPU says: "Go look at the `indirectBuffer` to find out how many vertices to draw."
                // 2. Why do we do this?
                //    - The Compute Shader calculated the connections on the GPU.
                //    - For the CPU to know the count, it would have to pause, wait for the GPU to finish,
                //      copy the count back to system RAM, and then issue the draw call. This kills performance.
                //    - With Indirect Drawing, the count stays on the GPU. The CPU issues the command blindly,
                //      keeping the pipeline moving fast without stalls.
                // 3. The Parameters:
                //    - `type: .line`: Interpret the vertex data as independent segments (Vertex 0-1 is a line, Vertex 2-3 is a line).
                //    - `indirectBuffer`: The buffer containing the `MTLDrawPrimitivesIndirectArguments` struct we reset at the beginning.
                //      (The Compute Shader has since updated the `vertexCount` inside this buffer).
                enc.drawPrimitives(type: .line, indirectBuffer: indirectBuffer, indirectBufferOffset: 0)
                
                // --- Finalize Render Commands (The "Cut!" Command) ---
                // Tells the Render Command Encoder that we are finished issuing draw calls for this frame.
                // 1. The Closure:
                //    - Just like we had to close the Compute Encoder earlier, we must explicitly close the Render Encoder.
                //    - This signals to Metal that the "Drawing Phase" is complete and no more pixels will be touched.
                // 2. The Packaging:
                //    - At this moment, the encoder validates all the commands (did you set a pipeline? did you bind buffers?)
                //      and seals them into the Command Buffer.
                // 3. The Consequence:
                //    - Once this method is called, the `enc` object becomes invalid.
                //    - Attempting to call `enc.drawPrimitives` after this line will crash the app.
                enc.endEncoding()
            }
            
            // --- Schedule the Display (The Reveal) ---
            // Registers a specialized command telling the system: "When the GPU finishes this work, show the result on screen."
            // 1. The "Swap Chain" Mechanism:
            //    - Modern graphics use "Double Buffering."
            //    - You have been drawing into a "Back Buffer" (a hidden canvas). The screen is currently showing the "Front Buffer."
            //    - This command tells Core Animation to swap them: The Back Buffer becomes visible, and the old Front Buffer is recycled for the next frame.
            // 2. The Timing:
            //    - CRITICAL: This does not update the screen *now*.
            //    - It adds a "Present" instruction to the end of the Command Buffer queue.
            //    - The screen will only update after the GPU has finished every single command we added earlier (Compute + Render).
            // 3. The Object (`drawable`):
            //    - This is the texture we asked the `CAMetalLayer` for at the very start of the frame.
            //    - If you forget this line, the GPU will do all the work, calculate every pixel, and then... do nothing. The screen will remain black or frozen.
            cb.present(drawable)
            
            // --- Submit the Work (The Launch Button) ---
            // Finalizes the command buffer and pushes it into the Command Queue for execution.
            // 1. The Transition (Recording -> Execution):
            //    - Up until this exact line, absolutely nothing has happened on the GPU.
            //    - We have only been "Encoding" (writing a To-Do list).
            //    - `commit()` is the act of handing that To-Do list to the GPU driver.
            // 2. The Queue:
            //    - The GPU might be busy finishing the previous frame.
            //    - This command buffer gets added to the back of the line (The Command Queue).
            //    - The GPU will execute it as soon as it's free, strictly in the order it was received.
            // 3. Asynchronous Execution:
            //    - The CPU does NOT wait here. It immediately continues to the next line of code (or the next frame loop).
            //    - This allows the CPU and GPU to work in parallel: The CPU starts calculating Frame 2 while the GPU is still drawing Frame 1.
            cb.commit()
        }
    }
}

struct Matrix {
    // --- Define the Lens Builder (Perspective Projection Factory) ---
    // A utility function that generates the mathematical matrix representing a specific camera lens.
    // 1. The Purpose:
    //    - In 3D graphics, you need to mathematically define how the "camera" sees the world.
    //    - This function calculates a 4x4 grid of numbers (a Matrix) that performs the "Perspective Divide."
    //    - It makes parallel lines appear to converge at a distance (like train tracks), creating depth.
    // 2. The Visualizer (The Frustum):
    //    - Imagine a pyramid with the top cut off. The camera is at the pointy end.
    //    - Everything *inside* this pyramid is drawn. Everything *outside* is clipped (ignored).
    // 3. The Parameters:
    //    - `fovy`: (Field of View Y) How "wide" the lens is vertically. Large = Wide Angle (GoPro). Small = Zoom (Binoculars).
    //    - `aspect`: (Width / Height) Ensures the pyramid matches the screen shape so images don't look squashed.
    //    - `near`: The closest distance the camera can focus on. (Prevents divide-by-zero errors at Z=0).
    //    - `far`: The maximum draw distance. (Prevents drawing infinite stars and wasting GPU power).
    // 4. Return Type (`matrix_float4x4`):
    //    - A standard Apple SIMD type (Single Instruction, Multiple Data).
    //    - It is a struct containing 4 columns of 4 floats, highly optimized for CPU/GPU math.
    static func perspective(fovy: Float, aspect: Float, near: Float, far: Float) -> matrix_float4x4 {
        
        // --- Calculate the Focal Length (Zoom Factor) ---
        // Determines how much the scene is "zoomed in" based on the Field of View (FOV).
        // 1. The Geometry:
        //    - Imagine a right-angled triangle where the camera is at the corner.
        //    - The `fovy` is the full vertical angle of view. We cut it in half (`/ 2`) to get a right triangle.
        // 2. The Tangent (`tan`):
        //    - `tan(angle) = Opposite / Adjacent`.
        //    - If the screen is at distance 1 (Adjacent), `tan(fov/2)` gives us the height of the view at that distance.
        // 3. The Inversion (`1 / ...`):
        //    - We want the *scaling factor*.
        //    - Small FOV (Zoomed in) -> Small tan -> Large `f` -> Objects appear BIG.
        //    - Large FOV (Wide angle) -> Large tan -> Small `f` -> Objects appear SMALL.
        //    - This `f` value will be placed directly into the matrix to scale X and Y coordinates.
        let f = 1 / tan(radians(from: fovy) / 2)
        
        // --- Construct the Matrix Columns (The Math Engine) ---
        // Assembles the 4 columns that make up the projection matrix.
        // 1. Column 0 (X-Axis Scaling): `f / aspect`
        //    - Scales the horizontal coordinates.
        //    - Why divide by aspect? If your screen is twice as wide as it is tall (aspect = 2.0),
        //      Metal spreads the same math over a wider area, making everything look fat.
        //    - We divide X by 2.0 to "squish" it back to the correct proportion.
        // 2. Column 1 (Y-Axis Scaling): `f`
        //    - Scales the vertical coordinates based purely on the Field of View.
        // 3. Column 2 (Z-Axis Normalization): `(far + near) / (near - far)` AND `-1`
        //    - The Math: Remaps depth values (e.g., 0.1 to 100) into Metal's normalized range (0 to 1).
        //    - The `-1` (CRITICAL): This is the "Perspective Switch."
        //      - It copies the point's original Z-depth into the `W` component.
        //      - Later, the GPU automatically divides X and Y by W (Perspective Divide).
        //      - Since W = Z, the GPU does `X / Z`. As Z gets bigger (further away), X gets smaller.
        //      - This is the exact mathematical operation that makes distant objects look small!
        // 4. Column 3 (Z-Axis Translation): `(2 * far * near) / (near - far)`
        //    - A constant offset needed to slide the Z-values into the correct range.
        //
        return matrix_float4x4(columns: (
            SIMD4<Float>(f / aspect, 0, 0, 0),
            SIMD4<Float>(0, f, 0, 0),
            SIMD4<Float>(0, 0, (far + near) / (near - far), -1),
            SIMD4<Float>(0, 0, (2 * far * near) / (near - far), 0)
        ))
    }
    
    // --- Define the Camera Matrix Builder (The "Tripod" Setter) ---
    // A utility function that calculates the "View Matrix."
    // 1. The Purpose:
    //    - This matrix answers the question: "If I place a camera at X, looking at Y, with my head tilted Z way...
    //      how do I have to rotate and move the entire world so that the camera ends up at (0,0,0) looking forward?"
    //    - Remember: In 3D graphics, the camera is fixed. We move the universe around the camera.
    // 2. The Vector Math (The Basis Vectors):
    //    - To define a camera, we need 3 perpendicular arrows (Vectors):
    //      1. Forward (Z): The direction from the target TO the camera.
    //      2. Right (X): Pointing out the right ear of the camera.
    //      3. Up (Y): Pointing out the top of the camera.
    // 3. The Parameters:
    //    - `eye`: The physical position of the camera in the world (e.g., [0, 5, 10]).
    //    - `center`: The point the camera is focusing on (e.g., [0, 0, 0]).
    //    - `up`: A hint vector indicating which way is generally "up" (usually [0, 1, 0]).
    //      (The math inside will use this hint to calculate the "Perfect Up" vector later).
    static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> matrix_float4x4 {
        
        // --- Calculate the Forward Vector (The Z Axis) ---
        // Determines the direction the camera is facing (or rather, the opposite).
        // 1. The Subtraction (`eye - center`):
        //    - Vector math rule: `Destination - Origin = Vector from Origin to Destination`.
        //    - Here: `CameraPosition - TargetPosition` = Vector pointing FROM the target TO the camera.
        // 2. The "Backwards" Convention:
        //    - Wait, shouldn't "Forward" point *at* the target?
        //    - In standard Metal/OpenGL (Right-Handed Coordinates), the camera always looks down the Negative Z-axis.
        //    - Therefore, the Positive Z-axis points *behind* the camera.
        //    - This line calculates that backward-pointing vector.
        // 3. The Normalization:
        //    - We scale the vector so its length is exactly 1.0.
        //    - We only care about the *direction*, not how far away the camera is.
        let z = normalize(eye - center)
        
        // --- Calculate the Right Vector (The X Axis) ---
        // Determines which direction is "Right" relative to the camera.
        // 1. The Cross Product (`cross(up, z)`):
        //    - A magic vector math operation: "Give me a vector that is 90 degrees perpendicular to BOTH of these two vectors."
        //    - Imagine your body. `up` is your spine. `z` is the direction behind you.
        //    - The Cross Product automatically finds the direction pointing out of your right ear.
        // 2. The Orthogonalization:
        //    - Even if the `up` hint you gave wasn't perfectly perpendicular to `z`, this operation
        //      forces the result to be perfectly square (90 degrees) to the `z` axis.
        //    - This ensures our camera coordinate system is a perfect grid, not skewed.
        let x = normalize(cross(up, z))
        
        // --- Calculate the True Up Vector (The Y Axis) ---
        // Determines the final "Up" direction for the camera, ensuring a perfect 90-degree angle.
        // 1. The Cross Product Again (`cross(z, x)`):
        //    - We take the Backward vector (Z) and the Right vector (X).
        //    - The cross product gives us the vector perpendicular to both: The Up vector (Y).
        // 2. Why not just use the `up` parameter?
        //    - The `up` you passed in (0,1,0) was just a "Hint" or a "Suggestion."
        //    - If you are looking down at a 45-degree angle, your camera's local "Up" is not (0,1,0). It's tilted.
        //    - This calculation forces the Y-axis to be perfectly perpendicular to X and Z, fixing any tilt errors from the hint.
        // 3. Mathematical Perfection:
        //    - Note we don't need `normalize()` here.
        //    - Since `z` and `x` are already unit length (1.0) and perfectly perpendicular (90°),
        //      their cross product is mathematically guaranteed to be unit length (1.0).
        let y = cross(z, x)
        
        // --- Assemble the View Matrix (The "Inverse" World) ---
        // Combines the 3 vectors and the position into the final 4x4 transformation matrix.
        // 1. The Strategy (Inverse Transformation):
        //    - Remember: We aren't moving the camera; we are moving the *world* in the opposite direction.
        //    - To "undo" the camera's rotation, we need the *Inverse* of the rotation matrix.
        //    - Fun Math Fact: For rotation matrices, the Inverse is just the Transpose (swapping rows and columns).
        // 2. Columns 0, 1, 2 (The Rotation):
        //    - Notice the pattern: `x.x, y.x, z.x`. We are mixing the components.
        //    - Normally, the X-vector goes in Column 0. Here, we put the *X-components* of all vectors in Column 0.
        //    - This effectively performs the Transpose (Inverse Rotation) automatically.
        // 3. Column 3 (The Translation):
        //    - We need to move the world so the camera sits at (0,0,0).
        //    - We can't just put `-eye` here because we rotated the axes!
        //    - `-dot(x, eye)` calculates: "How far do I have to move along this *new* rotated axis?"
        //    - It projects the camera's position onto the new camera axes to find the correct offset.
        return matrix_float4x4(columns: (
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-dot(x, eye), -dot(y, eye), -dot(z, eye), 1)
        ))
    }
    
    // --- Define the Rotation Matrix Builder (The Spinner) ---
    // Generates a matrix that rotates any point around an arbitrary 3D axis.
    // 1. The Concept (Axis-Angle Rotation):
    //    - Unlike simple 2D rotation (just X and Y), 3D rotation requires an "Axle" to spin around.
    //    - The `axis` vector defines this axle (e.g., [0,1,0] is a vertical pole).
    //    - The `angle` defines how far to twist the handle.
    // 2. The Input Requirements:
    //    - `angle`: Must be in Radians, not Degrees. (0 to 2π).
    //    - `axis`: The direction vector.
    // 3. The Math (Rodrigues' Rotation Formula):
    //    - This function implements a famous mathematical recipe that combines:
    //      - The Identity Matrix (doing nothing).
    //      - The Cross Product Matrix (spinning 90 degrees).
    //      - The Tensor Product (projecting onto the axis).
    //    - It blends these based on the Sin and Cos of the angle to get the perfect rotation.
    static func rotation(angle: Float, axis: SIMD3<Float>) -> matrix_float4x4 {
        
        // --- Pre-calculate Cosine (The "Anchor" Value) ---
        // Calculates the cosine of the rotation angle theta (θ).
        // 1. The Geometry:
        //    - In circular motion, position is defined by (x = cos θ, y = sin θ).
        //    - `c` represents the component of the vector that stays "aligned" with the original axes.
        //    - If angle is 0, cos(0) = 1. The object doesn't move.
        // 2. Optimization:
        //    - The final 4x4 matrix formula uses `cos(angle)` in multiple places (specifically along the diagonal).
        //    - Instead of asking the CPU/GPU to calculate `cos` 4 times, we do it once here and reuse the result `c`.
        let c = cos(angle)
        
        // --- Pre-calculate Sine (The "Twist" Value) ---
        // Calculates the sine of the rotation angle theta (θ).
        // 1. The Geometry:
        //    - While Cosine handles the "static" part, Sine handles the "movement."
        //    - `s` determines how much the X-axis bleeds into the Y-axis (and vice versa).
        //    - If angle is 90 degrees, sin(90) = 1. The rotation is at its maximum "twist."
        // 2. The Role in the Formula:
        //    - You will see `s` multiplied by the axis components (x, y, z) in the off-diagonal parts of the matrix.
        //    - This is what physically pushes a point from one quadrant to another during rotation.
        let s = sin(angle)
        
        // --- Normalize the Axis Vector (The "Unit" Standard) ---
        // Ensures the rotation axis has a length of exactly 1.0, making it a pure direction.
        // 1. The Problem:
        //    - The mathematical formula we are about to use assumes the axis is a "Unit Vector."
        //    - If you pass an axis like (0, 5, 0), it points up, but it's "5 units long."
        //    - If we plug "5" into the matrix math, the object won't just rotate; it will stretch and distort 5x bigger!
        // 2. The Solution (`normalize`):
        //    - This function divides the vector by its own length.
        //    - Example: Input (0, 5, 0) -> Output (0, 1, 0).
        //    - Example: Input (1, 1, 0) [Length ~1.41] -> Output (0.707, 0.707, 0) [Length 1.0].
        // 3. The Result (`a`):
        //    - `a` now represents the *pure direction* of rotation, stripped of any size or magnitude information.
        let a = normalize(axis)
        
        // --- Pre-calculate the Complement (The "Inverted" Anchor) ---
        // Calculates (1 - cos(θ)), a critical term in 3D rotation math.
        // 1. The Mathematical Name:
        //    - In the Rodrigues' Rotation Formula, this term scales the "Axis Projection."
        //    - While `c` (cosine) keeps points where they are, and `s` (sine) spins them,
        //      `t` helps define the specific axis we are spinning around.
        // 2. The Usage:
        //    - You will see `t` multiplied by the axis components squared (e.g., `t * x * x`).
        //    - This ensures that points *on* the axis of rotation don't move, while points
        //      further away from the axis get rotated correctly.
        // 3. Optimization:
        //    - Like `c` and `s`, this exact value (1 - cos) is used 6 or 7 times in the final matrix grid.
        //    - Computing it once here prevents the GPU/CPU from doing the subtraction repeatedly.
        let t = 1 - c
        
        // --- Construct the Rotation Matrix (The Rodrigues Recipe) ---
        // Assembles the final 4x4 grid using the pre-calculated trigonometry values.
        // 1. The Matrix Structure (Column-Major):
        //    - Column 0: Describes where the old X-axis ends up after rotation.
        //    - Column 1: Describes where the old Y-axis ends up.
        //    - Column 2: Describes where the old Z-axis ends up.
        // 2. The Diagonal Terms (e.g., `t * a.x * a.x + c`):
        //    - These control how much of the original axis remains "pure."
        //    - If angle is 0, `t=0` and `c=1`, so this simplifies to just `1`. (Identity Matrix).
        // 3. The Off-Diagonal Terms (e.g., `... + a.z * s` vs `... - a.z * s`):
        //    - These terms create the "twist."
        //    - Notice the pattern: One side adds Sine (`+ s`), the mirrored side subtracts Sine (`- s`).
        //    - This asymmetry is what causes the circular motion. If they were both `+`, it would just be a shear/stretch.
        // 4. Column 3 (Identity Translation):
        //    - `SIMD4<Float>(0, 0, 0, 1)`
        //    - This tells the GPU: "Do not move the object's position (Translation = 0)."
        //    - Pure rotation happens around the origin (0,0,0). To rotate around a specific point, you would need to translate, rotate, then translate back.
        return matrix_float4x4(columns: (
            SIMD4<Float>(t * a.x * a.x + c, t * a.x * a.y + a.z * s, t * a.x * a.z - a.y * s, 0),
            SIMD4<Float>(t * a.x * a.y - a.z * s, t * a.y * a.y + c, t * a.y * a.z + a.x * s, 0),
            SIMD4<Float>(t * a.x * a.z + a.y * s, t * a.y * a.z - a.x * s, t * a.z * a.z + c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }
    
    // --- Angle Conversion Helper (The Translator) ---
    // Converts "Human" angles (Degrees) into "Math" angles (Radians).
    // 1. The Language Barrier:
    //    - Humans think in Degrees (0° to 360°). It's intuitive (90° is a right angle).
    //    - Computers, CPUs, and GPUs (specifically trigonometric functions like sin/cos) think in Radians (0 to 2π).
    //    - A full circle in Radians is approx 6.28 (2 * Pi).
    // 2. The Formula:
    //    - `Radians = Degrees * (Pi / 180)`.
    //    - Swift's Standard Library usually handles this, but having a helper keeps the code clean.
    // 3. Usage:
    //    - We use this specifically for the `perspective` projection function (FOV) and the rotation calculations.
    static func radians(from degrees: Float) -> Float {
        
        // --- Execute the Conversion (The Formula) ---
        // Applies the standard mathematical ratio to translate the unit of measurement.
        // 1. The Ratio (π / 180):
        //    - A half-circle is 180 degrees.
        //    - A half-circle is also exactly π (3.14159...) radians.
        //    - Therefore, 1 Degree = (π / 180) Radians.
        // 2. The Calculation:
        //    - We multiply your input (`degrees`) by this "conversion factor."
        //    - Example: 90 * (π / 180) = π / 2 (approx 1.57).
        // 3. Hardware Reality:
        //    - If you pass `90.0` directly to `sin()`, the computer thinks you mean "90 radians"
        //      (which is about 14 full spins around the circle), resulting in a seemingly random number.
        return degrees * .pi / 180
    }
}


extension Color {
    func toSIMD4() -> SIMD4<Float> {
        let uiColor = UIColor(self)
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        uiColor.getRed(&r, green: &g, blue: &b, alpha: &a)
        return SIMD4<Float>(Float(r), Float(g), Float(b), Float(a))
    }
}
