import Metal
import RealityKit
import SwiftUI

struct MarchingCubesColorBlobView: View {
    @Environment(\.horizontalSizeClass) var horizontalSizeClass
    
    @State var entity: Entity?
    @State var mesh: LowLevelMesh?
    @State var positions: [SIMD3<Float>] = []
    @State var targets: [SIMD3<Float>] = []
    @State var radii: [Float] = []
    @State var colors: [SIMD3<Float>] = []
    @State var speeds: [Float] = []
    @State var timer: Timer?
    @State var lastFrameTime = CACurrentMediaTime()
    @State var sphereCountUI: Int = 24
    @State var smoothK: Float = 0.055
    @State var targetRadius: Float = 0.0125
    @State var radiusVariance: Float = 0.3
    @State var speed: Float = 0.25
    @State var roughness: Float = 0.5
    @State var metallic: Float = 0.0
    @State var specular: Float = 0.5
    @State var iblIntensityExponent: Float = 1.0
    @State var standardScale: SIMD3<Float> = .init(1, 1, 1)
    @State var visibilityScale: Float = 4.0
    @State var yRotation: Float = 0.0 // radians
    @State var reseedTask:Task<Void, Never>? = nil
    let tiltQuat = simd_quatf(angle: .pi / 18, axis: SIMD3<Float>(1, 0, 0))
    
    enum RadiusScalingMode { case average, maxAxis }
    @State var radiusScalingMode: RadiusScalingMode = .average
    
    // Grid sizing
    let volumeRadius: Float = 0.175
    var cellsPerAxis: UInt32 = 80
    var cells: SIMD3<UInt32> { SIMD3<UInt32>(cellsPerAxis, cellsPerAxis, cellsPerAxis) }
    var cellSize: SIMD3<Float> {
        let ratio = volumeRadius / Float(cellsPerAxis) * 2
        return SIMD3<Float>(ratio, ratio, ratio)
    }
    
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let computePipelineState: MTLComputePipelineState
    let vertexCountBuffer: MTLBuffer
    let spheresBuffer: MTLBuffer
    
    let maxSpheres = 64
    struct SphereData {
        var center: SIMD3<Float>
        var radius: Float
        var color: SIMD3<Float>
        var pad: Float = 0
    }
    
    enum ShaderGraphParameter: String {
        case roughness
        case metallic
        case specular
    }
    
    init() {
        let device = MTLCreateSystemDefaultDevice()!
        self.device = device
        self.commandQueue = device.makeCommandQueue()!
        let library = device.makeDefaultLibrary()!
        let function = library.makeFunction(name: "generateMarchingCubesColorBlobMesh")!
        self.computePipelineState = try! device.makeComputePipelineState(function: function)
        self.vertexCountBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)!
        self.spheresBuffer = device.makeBuffer(length: maxSpheres * MemoryLayout<SphereData>.stride, options: .storageModeShared)!
    }
    
    fileprivate func createEntity(_ content: RealityViewCameraContent, rootEntity:AnchorEntity) async {
        let maxCellCount = Int(cells.x * cells.y * cells.z)
        let vertexCapacity = 15 * maxCellCount
        let indexCapacity = vertexCapacity
        
        do {
            let lowLevelMesh = try VertexPositionNormalColor.initializeMesh(vertexCapacity: vertexCapacity,
                                                                             indexCapacity: indexCapacity)
            let meshResource = try await MeshResource(from: lowLevelMesh)
            if let material = await getMaterial() {
                print("Loaded material")
                let entity = ModelEntity(mesh: meshResource, materials: [material])
                entity.scale = SIMD3<Float>(repeating: visibilityScale)
                entity.orientation = tiltQuat
                rootEntity.addChild(entity)
                self.mesh = lowLevelMesh
                self.entity = entity
            } else {
                print("Did NOT load material, using backup")
                var material = PhysicallyBasedMaterial()
                material.roughness = .init(floatLiteral: roughness)
                material.metallic = .init(floatLiteral: metallic)
                material.specular = .init(floatLiteral: specular)
                let entity = ModelEntity(mesh: meshResource, materials: [material])
                entity.scale = SIMD3<Float>(repeating: visibilityScale)
                entity.orientation = tiltQuat
                rootEntity.addChild(entity)
                self.mesh = lowLevelMesh
                self.entity = entity
            }
        } catch {
            print(error)
        }
    }

    @State private var reseed: ((Int) async -> Void)?

    
    fileprivate func metaballRealityView() -> some View {
        return RealityView { content in
            content.camera = RealityViewCamera.spatialTracking
            let sceneRootEntity = AnchorEntity(world: .zero)
            let environmentResourceName = "Overcast"
            
            self.reseed = { _ in
                if let reseedTask, !reseedTask.isCancelled {
                    await reseedSpheres(count: sphereCountUI)
                }
            }
            defer {
                Task {
                    await reseed?(sphereCountUI)
                }
                _ = content.subscribe(to: SceneEvents.Update.self) { event in
                    updateTimer(deltaTime: event.deltaTime)
                }
            }
            
            await createEntity(content, rootEntity: sceneRootEntity)

            guard let env = try? await EnvironmentResource(named: environmentResourceName, in: Bundle.main) else {
                content.add(sceneRootEntity)
                return
            }
            
            // 2) Image-based lighting so materials receive reflections
            var ibl = ImageBasedLightComponent(source: .single(env))
            ibl.intensityExponent = iblIntensityExponent
            sceneRootEntity.components.set(ibl)
            
            // 3) Optional: environment probe for diffuse/indirect capture
            let probe = VirtualEnvironmentProbeComponent.Probe(environment: env)
            sceneRootEntity.components.set(VirtualEnvironmentProbeComponent(source: .single(probe)))
            content.add(sceneRootEntity)
        }
        .onChange(of: sphereCountUI) { _ , newValue in
            reseedTask?.cancel()
            reseedTask = Task { await reseed?(newValue) }
        }
    }
    
    var body: some View {
        GeometryReader { geometry in
            if horizontalSizeClass == .compact {
                VStack(spacing:0) {
                    metaballRealityView()
                        .frame(width:geometry.size.width, height:geometry.size.width, alignment:.center)
                    ScrollView {
                        VStack {
                            VStack {
                                Text("Spheres: \(sphereCountUI)")
                                Spacer()
                                Slider(value: Binding(get: { Double(sphereCountUI) },
                                                      set: { newVal in
                                    sphereCountUI = Int(newVal)
                                }),
                                       in: 1...Double(maxSpheres), step: 1)
                            }
                            Divider()
                            VStack {
                                Text("Scale: \(standardScale.x)\t\(standardScale.y)\t\(standardScale.z)")
                                Spacer()
                                Slider(value: Binding(get: { Double(standardScale.x) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(Float(newVal), standardScale.y, standardScale.z)
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                                Spacer()
                                Slider(value: Binding(get: { Double(standardScale.y) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(standardScale.x, Float(newVal), standardScale.z)
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                                Spacer()
                                Slider(value: Binding(get: { Double(standardScale.z) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(standardScale.x, standardScale.y, Float(newVal))
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                            }
                            Spacer()
                            Picker("Radius scaling", selection: $radiusScalingMode) {
                                Text("Average").tag(RadiusScalingMode.average)
                                Text("Max Axis").tag(RadiusScalingMode.maxAxis)
                            }
                            .pickerStyle(.segmented)
                            Divider()
                            VStack {
                                Text("Target Radius: \(targetRadius, specifier: "%.4f")")
                                Spacer()
                                Slider(value: Binding(get: { Double(targetRadius) },
                                                      set: { newVal in
                                    targetRadius = Float(newVal)
                                }),
                                       in: 0.005...0.05)
                            }
                            Divider()
                            VStack {
                                Text("Radius Variance: \(radiusVariance*100, specifier: "%.1f")%")
                                Spacer()
                                Slider(value: Binding(get: { Double(radiusVariance) },
                                                      set: { newVal in
                                    radiusVariance = Float(newVal)
                                }),
                                       in: 0.0...1.0)
                                
                            }
                            
                            Divider()
                            VStack {
                                Text("Speed: \(speed, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $speed, in: 0.0...1.0)
                            }
                            Divider()
                            VStack {
                                Text("Visibility Scale: \(visibilityScale, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $visibilityScale, in: 0.5...8.0)
                            }
                            Divider()
                            VStack {
                                Text("IBL Intensity Exponent: \(iblIntensityExponent, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $iblIntensityExponent, in: 0.5...2.0)
                            }
                            Divider()
                            VStack {
                                Text("Roughness: \(roughness, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $roughness, in: 0...1.0)
                            }
                            .onChange(of: roughness) {
                                try? setShaderGraphParameterValue(.roughness, value: roughness)
                                try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)
                            }
                            Divider()
                            VStack {
                                Text("Metallic: \(metallic, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $metallic, in: 0...1)
                            }
                            .onChange(of: metallic) {
                                try? setShaderGraphParameterValue(.metallic, value: metallic)
                                try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)
                            }
                            Divider()
                            VStack {
                                Text("Specular: \(specular, specifier: "%.2f")")
                                Spacer()
                                Slider(value: $specular, in: 0...1)
                            }
                            .onChange(of: specular) {
                                try? setShaderGraphParameterValue(.specular, value: specular)
                                try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)
                            }
                            .onChange(of: standardScale) {
                                if let entity = entity {
                                    entity.scale = SIMD3<Float>(repeating: visibilityScale)
                                }
                            }
                            .onChange(of:visibilityScale) {
                                if let entity = entity {
                                    entity.scale = SIMD3<Float>(repeating: visibilityScale)
                                }
                            }
                        }
                    }
                }
                
            } else {
                VStack(spacing: 40) {
                    metaballRealityView()
                        .frame(width:geometry.size.width, height:geometry.size.width, alignment:.center)
                    VStack {
                        HStack {
                            Text("Spheres: \(sphereCountUI)")
                            Spacer()
                            Slider(value: Binding(get: { Double(sphereCountUI) },
                                                  set: { newVal in
                                sphereCountUI = Int(newVal)
                            }),
                                   in: 1...Double(maxSpheres), step: 1)
                            .frame(width: 300)
                        }
                        HStack {
                            Text("Target Radius: \(targetRadius, specifier: "%.4f")")
                            Spacer()
                            Slider(value: Binding(get: { Double(targetRadius) },
                                                  set: { newVal in
                                targetRadius = Float(newVal)
                            }),
                                   in: 0.005...0.05)
                            .frame(width: 300)
                        }
                        HStack {
                            Text("Radius Variance: \(radiusVariance*100, specifier: "%.1f")%")
                            Spacer()
                            Slider(value: Binding(get: { Double(radiusVariance) },
                                                  set: { newVal in
                                radiusVariance = Float(newVal)
                            }),
                                   in: 0.0...1.0)
                            .frame(width: 300)
                        }
                        HStack {
                            Text("Speed: \(speed, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $speed, in: 0.0...1.0)
                                .frame(width: 300)
                        }
                        HStack {
                            Text("Visibility Scale: \(visibilityScale, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $visibilityScale, in: 0.5...8.0)
                                .frame(width: 300)
                        }
                        HStack {
                            Text("IBL Intensity Exponent: \(iblIntensityExponent, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $iblIntensityExponent, in: 0.5...2.0)
                                .frame(width: 300)
                        }
                        HStack {
                            Text("Scale: \(standardScale.x)\t\(standardScale.y)\t\(standardScale.z)")
                            Spacer()
                            VStack(spacing: 4) {
                                Slider(value: Binding(get: { Double(standardScale.x) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(Float(newVal), standardScale.y, standardScale.z)
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                                Slider(value: Binding(get: { Double(standardScale.y) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(standardScale.x, Float(newVal), standardScale.z)
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                                Slider(value: Binding(get: { Double(standardScale.z) },
                                                      set: { newVal in
                                    standardScale = SIMD3<Float>(standardScale.x, standardScale.y, Float(newVal))
                                }),
                                       in: 0...Double(10.0), step: 0.25)
                            }
                            .frame(width: 300)
                            
                            Picker("Radius scaling", selection: $radiusScalingMode) {
                                Text("Average").tag(RadiusScalingMode.average)
                                Text("Max Axis").tag(RadiusScalingMode.maxAxis)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 300)
                        }
                        
                        HStack {
                            Text("Roughness: \(roughness, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $roughness, in: 0...1.0)
                                .frame(width: 300)
                        }
                        .onChange(of: roughness) {
                            try? setShaderGraphParameterValue(.roughness, value: roughness)
                            try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)
                        }
                        
                        HStack {
                            Text("Metallic: \(metallic, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $metallic, in: 0...1)
                                .frame(width: 300)
                        }
                        .onChange(of: metallic) {
                            try? setShaderGraphParameterValue(.metallic, value: metallic)
                            try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)
                        }
                        
                        HStack {
                            Text("Specular: \(specular, specifier: "%.2f")")
                            Spacer()
                            Slider(value: $specular, in: 0...1)
                                .frame(width: 300)
                        }
                        .onChange(of: specular) {
                            try? setShaderGraphParameterValue(.specular, value: specular)
                            try? setPBRParameterValue(roughness: roughness, metallic: metallic, specular: specular)

                        }
                        .onChange(of: standardScale) {
                            if let entity = entity {
                                entity.scale = SIMD3<Float>(repeating: visibilityScale)
                            }
                        }
                        .onChange(of:visibilityScale) {
                            if let entity = entity {
                                entity.scale = SIMD3<Float>(repeating: visibilityScale)
                            }
                        }
                    }
                }
            }
        }
    }
}

// MARK: Timer / Animation
extension MarchingCubesColorBlobView {
    func startTimer() {
        stopTimer()
        lastFrameTime = CACurrentMediaTime()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { _ in
            let now = CACurrentMediaTime()
            let deltaTime = max(0.0, now - lastFrameTime)
            lastFrameTime = now
            updateSpheres(deltaTime: deltaTime)
            updateMesh()
        }
    }
    
    func updateTimer(deltaTime: TimeInterval) {
        let now = CACurrentMediaTime()
        lastFrameTime = now
        updateSpheres(deltaTime: deltaTime)
        
        let radiansPerSecond: Float = 10.0 * .pi / 180.0
        yRotation += radiansPerSecond * Float(deltaTime)
        if let entity = entity {
            let yQuat = simd_quatf(angle: yRotation, axis: SIMD3<Float>(0, 1, 0))
            entity.orientation = tiltQuat * yQuat
        }
        
        updateMesh()
    }
    
    func stopTimer() {
        timer?.invalidate()
        timer = nil
    }
}

// MARK: Sphere Size and Position
extension MarchingCubesColorBlobView {
    private func randomPositionWithPadding() -> SIMD3<Float> {
        let gridSizeWorldSpace = SIMD3<Float>(Float(cells.x), Float(cells.y), Float(cells.z)) * cellSize
        let minWorldSpace = -0.5 * gridSizeWorldSpace
        let maxWorldSpace = minWorldSpace + gridSizeWorldSpace
        return SIMD3<Float>(
            Float.random(in: minWorldSpace.x...maxWorldSpace.x),
            Float.random(in: minWorldSpace.y...maxWorldSpace.y),
            Float.random(in: minWorldSpace.z...maxWorldSpace.z)
        )
    }
    
    func reseedSpheres(count: Int) async {
        // Calculate min/max radius based on target and variance
        let varianceAmount = targetRadius * radiusVariance
        let minR = targetRadius - varianceAmount
        let maxR = targetRadius + varianceAmount
        
        positions = (0..<count).map { _ in randomPositionWithPadding() }
        targets   = (0..<count).map { _ in randomPositionWithPadding() }
        radii     = (0..<count).map { _ in Float.random(in: minR...maxR) }
        speeds    = (0..<count).map { _ in Float.random(in: 0.5...1.5) }
        colors    = (0..<count).map { i in
            let r: Float = i % 2 == 0 ? 1.0 : 0
            let g: Float = i % 2 == 0 ? 1.0 : 0
            let b: Float = i % 2 == 0 ? 1.0 : 0
            return SIMD3<Float>(r, g, b)
        }
    }
    
    func updateSpheres(deltaTime: TimeInterval) {
        guard positions.count == sphereCountUI else { return }
        
        for sphereIndex in 0..<sphereCountUI {
            let currentPosition = positions[sphereIndex]
            let targetPosition = targets[sphereIndex]
            var direction = (targetPosition - currentPosition)
            let distance = simd_length(direction)
            
            if distance < 1e-5 {
                targets[sphereIndex] = randomPositionWithPadding()
                continue
            }
            
            direction /= distance
            let movementStep = speed * speeds[sphereIndex] * Float(deltaTime) * volumeRadius * 1.5
            
            if movementStep >= distance {
                positions[sphereIndex] = targetPosition
                targets[sphereIndex] = randomPositionWithPadding()
            } else {
                positions[sphereIndex] = currentPosition + direction * movementStep
            }
        }
        
        // Write spheres to buffer
        let sphereDataPointer = spheresBuffer.contents().bindMemory(to: SphereData.self, capacity: maxSpheres)
        for sphereIndex in 0..<sphereCountUI {
            let avg = (standardScale.x + standardScale.y + standardScale.z) / 3.0
            let maxAxis = max(standardScale.x, max(standardScale.y, standardScale.z))
            let radiusScale = (radiusScalingMode == .average) ? avg : maxAxis
            sphereDataPointer[sphereIndex] = SphereData(
                center: positions[sphereIndex],
                radius: radii[sphereIndex] * radiusScale,
                color: colors[sphereIndex]
            )
        }
    }
}

// MARK: Mesh
extension MarchingCubesColorBlobView {
    func updateMesh() {
        guard let mesh = mesh,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let computeEncoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        
        let gridSizeWorldSpace = SIMD3<Float>(Float(cells.x), Float(cells.y), Float(cells.z)) * cellSize
        let gridMinCornerWorldSpace = -0.5 * gridSizeWorldSpace
        let gridMaxCornerWorldSpace = gridMinCornerWorldSpace + gridSizeWorldSpace
        
        var params = MarchingCubesColorBlobParams(
            cells: cells,
            origin: gridMinCornerWorldSpace,
            cellSize: cellSize,
            isoLevel: 0.0,
            sphereCount: UInt32(sphereCountUI),
            smoothK: smoothK
        )
        
        // Reset vertex counter
        vertexCountBuffer.contents().bindMemory(to: UInt32.self, capacity: 1).pointee = 0
        
        // Acquire GPU-backed mesh buffers
        let vertexBuffer = mesh.replace(bufferIndex: 0, using: commandBuffer)
        let indexBuffer = mesh.replaceIndices(using: commandBuffer)
        
        // Encode compute
        computeEncoder.setComputePipelineState(computePipelineState)
        computeEncoder.setBuffer(vertexBuffer, offset: 0, index: 0)
        computeEncoder.setBuffer(indexBuffer, offset: 0, index: 1)
        computeEncoder.setBuffer(vertexCountBuffer, offset: 0, index: 2)
        computeEncoder.setBytes(&params, length: MemoryLayout<MarchingCubesColorBlobParams>.stride, index: 3)
        computeEncoder.setBuffer(spheresBuffer, offset: 0, index: 4)
        
        let threadsPerThreadgroup = MTLSize(width: 8, height: 8, depth: 4)
        let threadgroups = MTLSize(
            width: (Int(cells.x) + threadsPerThreadgroup.width - 1) / threadsPerThreadgroup.width,
            height: (Int(cells.y) + threadsPerThreadgroup.height - 1) / threadsPerThreadgroup.height,
            depth: (Int(cells.z) + threadsPerThreadgroup.depth - 1) / threadsPerThreadgroup.depth
        )
        computeEncoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
        computeEncoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        
        let vertexCount = Int(vertexCountBuffer.contents().bindMemory(to: UInt32.self, capacity: 1).pointee)
        let totalScale = standardScale * visibilityScale
        let boundsMin = gridMinCornerWorldSpace * totalScale
        let boundsMax = gridMaxCornerWorldSpace * totalScale
        mesh.parts.replaceAll([
            LowLevelMesh.Part(indexCount: vertexCount,
                              topology: .triangle,
                              bounds: BoundingBox(min: boundsMin, max: boundsMax))
        ])
        
        // Removed scaling of entity.transform.scale to standardScale as requested
    }
}

// MARK: Material
extension MarchingCubesColorBlobView {
    func getMaterial() async -> ShaderGraphMaterial? {
        do {
            // Create a basic ShaderGraphMaterial with a constant color output and PBR params
            var material = try await ShaderGraphMaterial(named: "/Root/GeometryColorPBRMaterial", from: "GeometryColorPBR")
            do {
                try material.setParameter(name: ShaderGraphParameter.roughness.rawValue, value: .float(roughness))
                try material.setParameter(name: ShaderGraphParameter.metallic.rawValue, value: .float(metallic))
                try material.setParameter(name: ShaderGraphParameter.specular.rawValue, value: .float(specular))
                return material
            } catch {
                // Fall through to fallback material
                return nil
            }
        } catch {
            // If even the fallback graph fails, return nil so callers can use PhysicallyBasedMaterial
            return nil
        }
    }
    
    func setShaderGraphParameterValue(_ parameter: ShaderGraphParameter, value: Float) throws {
        guard let entity = entity else { return }
        guard let modelComponent = entity.components[ModelComponent.self] else { return }
        guard var material = modelComponent.materials.first as? ShaderGraphMaterial else { return }
        try material.setParameter(name: parameter.rawValue, value: .float(value))
        entity.components[ModelComponent.self]?.materials = [material]
    }
    
    func setPBRParameterValue(roughness:Float, metallic: Float, specular:Float) throws {
        guard let entity = entity else { return }
        guard let modelComponent = entity.components[ModelComponent.self] else { return }
        guard var material = modelComponent.materials.first as? PhysicallyBasedMaterial else { return }
        material.roughness = .init(floatLiteral: roughness)
        material.metallic = .init(floatLiteral: metallic)
        material.specular = .init(floatLiteral: specular)

        entity.components[ModelComponent.self]?.materials = [material]
    }

}

#Preview { MarchingCubesColorBlobView() }
