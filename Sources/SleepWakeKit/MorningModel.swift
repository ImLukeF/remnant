import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// A second reading of a finished night. It hears the whole recording first, so every sound is measured against that
/// night's own quiet level and each half-minute is read with up to 50 minutes either side of it.
public struct MorningModel: Decodable, Sendable {
    public let identifier: String
    let coefficients: [[Double]]
    let intercepts: [Double]
    let smoothWidth: Int?

    public static let shipped = try! JSONDecoder().decode(MorningModel.self, from: Data(MorningModelData.json.utf8))
    /// Shorter recordings have too little night to set a quiet level from.
    public static let minimumEpochs = 60

    /// The chance of awake, light, deep and REM for each half-minute, from `MorningSound.rows`.
    public func probabilities(_ rows: [[Double]]) -> [[Double]] {
        let raw = Self.context(rows).map { features in
            let scores = zip(coefficients, intercepts).map { weights, intercept in
                zip(weights, features).reduce(intercept) { $0 + $1.0 * $1.1 }
            }
            let top = scores.max() ?? 0
            let raised = scores.map { exp($0 - top) }
            let total = raised.reduce(0, +)
            return raised.map { $0 / total }
        }
        let width = smoothWidth ?? 1
        guard width > 1, !raw.isEmpty else { return raw }
        let half = width / 2
        return raw.indices.map { index in
            let window = raw[max(0, index - half)...min(raw.count - 1, index + half)]
            let count = Double(window.count)
            return (0..<raw[index].count).map { stage in
                window.reduce(0.0) { $0 + $1[stage] } / count
            }
        }
    }

    public func stages(_ rows: [[Double]]) -> [SleepStage] {
        probabilities(rows).map { chances in SleepStage.allCases[chances.indices.max { chances[$0] < chances[$1] } ?? 1] }
    }

    /// Each measurement scaled to the night, then its average and spread over 2.5, 10, 25 and 50 minutes either side.
    static func context(_ rows: [[Double]]) -> [[Double]] {
        guard let width = rows.first?.count else { return [] }
        var scaled = rows
        for column in 0..<width {
            let values = rows.map { $0[column] }
            let middle = median(values), spread = deviation(values[...]) + 1e-6
            for row in rows.indices { scaled[row][column] = (rows[row][column] - middle) / spread }
        }
        let core = 48..<width  // loudness, movement and breathing
        return rows.indices.map { row in
            let near = scaled[max(0, row - 5)...min(rows.count - 1, row + 5)]
            let far = scaled[max(0, row - 20)...min(rows.count - 1, row + 20)]
            let medium = scaled[max(0, row - 50)...min(rows.count - 1, row + 50)]
            let cycle = scaled[max(0, row - 100)...min(rows.count - 1, row + 100)]
            var features = scaled[row]
            for window in [near, far] {
                features += (0..<width).map { column in window.reduce(0) { $0 + $1[column] } / Double(window.count) }
            }
            for window in [near, far] {
                features += core.map { column in deviation(window.map { $0[column] }[...]) }
            }
            for window in [medium, cycle] {
                features += core.map { column in window.reduce(0) { $0 + $1[column] } / Double(window.count) }
                features += core.map { column in deviation(window.map { $0[column] }[...]) }
            }
            return features
        }
    }

    static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted(), half = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2
    }

    static func deviation(_ values: ArraySlice<Double>) -> Double {
        let mean = values.reduce(0, +) / Double(values.count)
        return (values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count)).squareRoot()
    }
}

#if canImport(Accelerate)
/// Owns an immutable `FFTSetupD` created once and reused across frames; safe to share across threads.
private final class MorningFFTSetup: @unchecked Sendable {
    static let shared = MorningFFTSetup()
    let setup: FFTSetupD
    private init() {
        setup = vDSP_create_fftsetupD(10, FFTRadix(kFFTRadix2))! // 2^10 = 1024
    }
    deinit {
        vDSP_destroy_fftsetupD(setup)
    }
}
#endif

/// Turns a night's sound into one row of measurements per half-minute. Feed it the 16 kHz recording in order.
public struct MorningSound: Sendable {
    public static let sampleRate = 16_000
    static let size = 1_024, hop = 512, bands = 24
    static let framesPerSecond = Double(sampleRate) / Double(hop)
    static let epochFrames = Int(30 * framesPerSecond)

    private struct ContiguousFilter: Sendable {
        let startBin: Int
        let weights: [Double]
    }

    private let window: [Double]
    private let binHz: [Double]
    private let contiguousFilters: [ContiguousFilter]
    #if !canImport(Accelerate)
    private let reversed: [Int]
    private let rootsReal: [Double]
    private let rootsImaginary: [Double]
    private var real = [Double](repeating: 0, count: size)
    private var imaginary = [Double](repeating: 0, count: size)
    #else
    private var frameDouble = [Double](repeating: 0, count: size)
    private var splitReal = [Double](repeating: 0, count: size / 2)
    private var splitImag = [Double](repeating: 0, count: size / 2)
    private var power = [Double](repeating: 0, count: size / 2 + 1)
    private var logScratch = [Double](repeating: 0, count: 480 - 7 + 1)
    #endif
    private var pending: [Float] = []
    private var levels: [Float] = []      // 24 band levels in dB for every frame
    private var centroids: [Double] = []
    private var flatness: [Double] = []
    private var highBands: [Double] = []  // 2-7.5 kHz bedding/movement friction band in dB

    public init() {
        let size = Self.size
        window = (0..<size).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(size - 1)) }
        binHz = (0...(size / 2)).map { Double($0 * Self.sampleRate) / Double(size) }
        let mel = { (hz: Double) in 2595 * log10(1 + hz / 700) }
        let low = mel(100), high = mel(7_500)
        let edges = (0..<(Self.bands + 2)).map { 700 * (pow(10, (low + (high - low) * Double($0) / Double(Self.bands + 1)) / 2595) - 1) }
        contiguousFilters = (0..<Self.bands).map { band in
            let pairs: [(Int, Double)] = (0...(size / 2)).compactMap { index in
                let hz = Double(index * Self.sampleRate) / Double(size)
                let weight = min((hz - edges[band]) / (edges[band + 1] - edges[band]), (edges[band + 2] - hz) / (edges[band + 2] - edges[band + 1]))
                return weight > 0 ? (index, weight) : nil
            }
            guard let first = pairs.first?.0, let last = pairs.last?.0 else {
                return ContiguousFilter(startBin: 0, weights: [])
            }
            var dense = [Double](repeating: 0, count: last - first + 1)
            for (idx, w) in pairs { dense[idx - first] = w }
            return ContiguousFilter(startBin: first, weights: dense)
        }
        #if !canImport(Accelerate)
        let bits = size.trailingZeroBitCount
        reversed = (0..<size).map { index in (0..<bits).reduce(0) { $0 | ((index >> $1) & 1) << (bits - 1 - $1) } }
        rootsReal = (0..<(size / 2)).map { cos(-2 * Double.pi * Double($0) / Double(size)) }
        rootsImaginary = (0..<(size / 2)).map { sin(-2 * Double.pi * Double($0) / Double(size)) }
        #endif
    }

    public mutating func append(_ samples: UnsafeBufferPointer<Float>) {
        guard !samples.isEmpty else { return }
        pending.append(contentsOf: samples)
        let available = pending.count
        guard available >= Self.size else { return }
        let frameCount = (available - Self.size) / Self.hop + 1
        levels.reserveCapacity(levels.count + frameCount * Self.bands)
        centroids.reserveCapacity(centroids.count + frameCount)
        flatness.reserveCapacity(flatness.count + frameCount)
        highBands.reserveCapacity(highBands.count + frameCount)
        var offset = 0
        for _ in 0..<frameCount {
            frame(at: offset)
            offset += Self.hop
        }
        pending.removeFirst(offset)
    }

    private mutating func frame(at offset: Int) {
        let size = Self.size
        #if canImport(Accelerate)
        let half = size / 2
        // 1. Convert Float -> Double, remove DC mean, apply Hann window
        pending.withUnsafeBufferPointer { src in
            vDSP_vspdp(src.baseAddress! + offset, 1, &frameDouble, 1, vDSP_Length(size))
        }
        var mean = 0.0
        vDSP_meanvD(frameDouble, 1, &mean, vDSP_Length(size))
        var negMean = -mean
        vDSP_vsaddD(frameDouble, 1, &negMean, &frameDouble, 1, vDSP_Length(size))
        vDSP_vmulD(frameDouble, 1, window, 1, &frameDouble, 1, vDSP_Length(size))

        // 2. Real-to-complex hardware FFT via vDSP (returns 2 * standard DFT)
        splitReal.withUnsafeMutableBufferPointer { rBuf in
            splitImag.withUnsafeMutableBufferPointer { iBuf in
                var split = DSPDoubleSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                frameDouble.withUnsafeBufferPointer { fBuf in
                    fBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: half) { complexPtr in
                        vDSP_ctozD(complexPtr, 2, &split, 1, vDSP_Length(half))
                    }
                }
                vDSP_fft_zripD(MorningFFTSetup.shared.setup, &split, 1, 10, FFTDirection(kFFTDirection_Forward))

                // Extract DC (bin 0) and Nyquist (bin 512) packed into realp[0] and imagp[0]
                let dc = split.realp[0]
                let nyq = split.imagp[0]
                // Power spectrum for bins 0..<512, scaled by 0.25 to match standard unscaled DFT magnitude^2
                vDSP_zvmagsD(&split, 1, &power, 1, vDSP_Length(half))
                var quarter = 0.25
                var eps = 1e-20
                vDSP_vsmsaD(power, 1, &quarter, &eps, &power, 1, vDSP_Length(half))
                power[0] = 0.25 * dc * dc + 1e-20
                power[half] = 0.25 * nyq * nyq + 1e-20
            }
        }

        // 3. 24 Mel filterbank energies via contiguous vDSP dot products
        power.withUnsafeBufferPointer { pBuf in
            let base = pBuf.baseAddress!
            for filter in contiguousFilters {
                var sum = 0.0
                if !filter.weights.isEmpty {
                    vDSP_dotprD(base + filter.startBin, 1, filter.weights, 1, &sum, vDSP_Length(filter.weights.count))
                }
                levels.append(Float(10.0 * log10(sum + 1e-20)))
            }

            // 4. Spectral centroid, flatness (100..7500 Hz -> bins 7...480), and high-band energy (bins 128...480)
            let rangeCount = 480 - 7 + 1 // 474
            var total = 0.0
            vDSP_sveD(base + 7, 1, &total, vDSP_Length(rangeCount))
            var weighted = 0.0
            binHz.withUnsafeBufferPointer { hzBuf in
                vDSP_dotprD(base + 7, 1, hzBuf.baseAddress! + 7, 1, &weighted, vDSP_Length(rangeCount))
            }
            var highSum = 0.0
            let highCount = 480 - 128 + 1 // 353
            vDSP_sveD(base + 128, 1, &highSum, vDSP_Length(highCount))

            var n = Int32(rangeCount)
            vvlog(&logScratch, base + 7, &n)
            var logSum = 0.0
            vDSP_sveD(logScratch, 1, &logSum, vDSP_Length(rangeCount))

            let countD = Double(rangeCount)
            centroids.append(weighted / total)
            flatness.append(exp(logSum / countD) / (total / countD))
            highBands.append(10.0 * log10(highSum / Double(highCount) + 1e-20))
        }
        #else
        var mean = 0.0
        for index in 0..<size { mean += Double(pending[offset + index]) }
        mean /= Double(size)
        for index in 0..<size {
            real[reversed[index]] = (Double(pending[offset + index]) - mean) * window[index]
            imaginary[index] = 0
        }
        var width = 2
        while width <= size {
            let half = width / 2, step = size / width
            var start = 0
            while start < size {
                for index in 0..<half {
                    let rootReal = rootsReal[index * step], rootImaginary = rootsImaginary[index * step]
                    let a = start + index, b = a + half
                    let oddReal = real[b] * rootReal - imaginary[b] * rootImaginary
                    let oddImaginary = real[b] * rootImaginary + imaginary[b] * rootReal
                    real[b] = real[a] - oddReal; imaginary[b] = imaginary[a] - oddImaginary
                    real[a] += oddReal; imaginary[a] += oddImaginary
                }
                start += width
            }
            width *= 2
        }
        for index in 0...(size / 2) { real[index] = real[index] * real[index] + imaginary[index] * imaginary[index] + 1e-20 }
        for filter in contiguousFilters {
            var sum = 0.0
            for (k, w) in filter.weights.enumerated() { sum += real[filter.startBin + k] * w }
            levels.append(Float(10 * log10(sum + 1e-20)))
        }
        var total = 0.0, weighted = 0.0, logs = 0.0, highSum = 0.0
        for index in 7...480 {
            total += real[index]; logs += log(real[index])
            weighted += real[index] * binHz[index]
            if index >= 128 { highSum += real[index] }
        }
        let count = Double(480 - 7 + 1)
        centroids.append(weighted / total)
        flatness.append(exp(logs / count) / (total / count))
        highBands.append(10 * log10(highSum / Double(480 - 128 + 1) + 1e-20))
        #endif
    }

    static func percentile(_ sorted: [Double], _ share: Double) -> Double {
        let position = share * Double(sorted.count - 1), below = Int(position)
        return sorted[below] + (sorted[min(below + 1, sorted.count - 1)] - sorted[below]) * (position - Double(below))
    }

    /// One row for each half-minute that starts `starts` seconds into the recording; nil where the sound doesn't cover it.
    public func rows(starts: [TimeInterval]) -> [[Double]?] {
        let bands = Self.bands, frames = centroids.count, per = Self.epochFrames
        guard frames >= per else { return starts.map { _ in nil } }

        #if canImport(Accelerate)
        // Compute 10th-percentile floor per band using hardware-optimized vDSP_vsort on Float buffers
        var bandScratch = [Float](repeating: 0, count: frames)
        let floors: [Double] = (0..<bands).map { band in
            levels.withUnsafeBufferPointer { lBuf in
                vDSP_mmov(lBuf.baseAddress! + band, &bandScratch, 1, vDSP_Length(frames), vDSP_Length(bands), 1)
            }
            vDSP_vsort(&bandScratch, vDSP_Length(frames), 1)
            let position = 0.10 * Double(frames - 1)
            let below = Int(position)
            let lo = Double(bandScratch[below])
            let hi = Double(bandScratch[min(below + 1, frames - 1)])
            return lo + (hi - lo) * (position - Double(below))
        }
        var sortedHigh = highBands
        vDSP_vsortD(&sortedHigh, vDSP_Length(frames), 1)
        let halfHigh = frames / 2
        let highFloor = frames % 2 == 1 ? sortedHigh[halfHigh] : (sortedHigh[halfHigh - 1] + sortedHigh[halfHigh]) * 0.5
        var negHighFloor = -highFloor
        var highRel = [Double](repeating: 0, count: frames)
        vDSP_vsaddD(highBands, 1, &negHighFloor, &highRel, 1, vDSP_Length(frames))

        // Vectorized broadband loudness across bands 2..<16 (14 bands) using vForce vvexpf
        let ln10Over10: Float = Float(log(10.0) / 10.0)
        var loudSum = [Float](repeating: 0, count: frames)
        var tmp = [Float](repeating: 0, count: frames)
        var expTmp = [Float](repeating: 0, count: frames)
        var zeroF: Float = 0
        var scaleF = ln10Over10
        var nFrames = Int32(frames)
        for band in 2..<16 {
            levels.withUnsafeBufferPointer { lBuf in
                vDSP_mmov(lBuf.baseAddress! + band, &tmp, 1, vDSP_Length(frames), vDSP_Length(bands), 1)
            }
            var negFloor = Float(-floors[band])
            vDSP_vsadd(tmp, 1, &negFloor, &tmp, 1, vDSP_Length(frames))
            vDSP_vthres(tmp, 1, &zeroF, &tmp, 1, vDSP_Length(frames))
            vDSP_vsmul(tmp, 1, &scaleF, &tmp, 1, vDSP_Length(frames))
            vvexpf(&expTmp, tmp, &nFrames)
            vDSP_vadd(loudSum, 1, expTmp, 1, &loudSum, 1, vDSP_Length(frames))
        }
        var inv14: Float = 1.0 / 14.0
        vDSP_vsmul(loudSum, 1, &inv14, &loudSum, 1, vDSP_Length(frames))
        var loud = [Double](repeating: 0, count: frames)
        vDSP_vspdp(loudSum, 1, &loud, 1, vDSP_Length(frames))
        var epsD = 1e-20
        vDSP_vsaddD(loud, 1, &epsD, &loud, 1, vDSP_Length(frames))
        vvlog10(&loud, loud, &nFrames)
        var tenD = 10.0
        vDSP_vsmulD(loud, 1, &tenD, &loud, 1, vDSP_Length(frames))
        #else
        let floors = (0..<bands).map { band in
            Self.percentile((0..<frames).map { Double(levels[$0 * bands + band]) }.sorted(), 0.10)
        }
        let highFloor = MorningModel.median(highBands)
        let highRel = highBands.map { $0 - highFloor }
        let loud = (0..<frames).map { frame in
            10 * log10(((2..<16).reduce(0.0) { $0 + pow(10, max(Double(levels[frame * bands + $1]) - floors[$1], 0.0) / 10) } / 14.0) + 1e-20)
        }
        #endif

        return starts.map { seconds in
            let first = Int(seconds * Self.framesPerSecond)
            guard seconds >= 0, first <= frames - per else { return nil }
            let range = first..<(first + per)
            var means = [Double](repeating: 0, count: bands), spreads = [Double](repeating: 0, count: bands)
            for band in 0..<bands {
                let floor = floors[band]
                var sum = 0.0
                var sumSq = 0.0
                for frameIdx in range {
                    let v = max(Double(levels[frameIdx * bands + band]) - floor, 0.0)
                    sum += v
                    sumSq += v * v
                }
                let m = sum / Double(per)
                means[band] = m
                spreads[band] = max(0.0, sumSq / Double(per) - m * m).squareRoot()
            }
            let level = loud[range], sorted = level.sorted()
            let jitter = zip(level.dropFirst(), level).reduce(0) { $0 + abs($1.0 - $1.1) } / Double(per - 1)
            let wide = Self.breathing(loud[max(0, first - per)..<min(frames, first + 2 * per)])
            let narrow = Self.breathing(level)
            let pitch = centroids[range]
            let high = highRel[range]
            return means + spreads + [
                level.reduce(0, +) / Double(per), MorningModel.deviation(level),
                Self.percentile(sorted, 0.95) - Self.percentile(sorted, 0.05),
                Double(level.count { $0 > 10 }) / Double(per), Double(level.count { $0 > 20 }) / Double(per), jitter,
                pitch.reduce(0, +) / Double(per), MorningModel.deviation(pitch),
                flatness[range].reduce(0) { $0 + log($1) } / Double(per),
                wide.strength, wide.period, wide.peakSD, wide.rrvDisp, wide.specEnt,
                narrow.strength, narrow.period, narrow.peakSD, narrow.rrvDisp, narrow.specEnt,
                high.reduce(0, +) / Double(per), MorningModel.deviation(high),
                Double(high.count { $0 > 6 }) / Double(per), Double(high.count { $0 > 12 }) / Double(per),
            ]
        }
    }

    /// Breathing periodicity, harmonic peak stability, and spectral RRV dispersion/entropy (0.12-0.50 Hz).
    static func breathing(_ envelope: ArraySlice<Double>) -> (strength: Double, period: Double, peakSD: Double, rrvDisp: Double, specEnt: Double) {
        let step = 8, rate = framesPerSecond / Double(step)
        let values = Array(envelope)
        let coarse = (0..<(values.count / step)).map { block in values[(block * step)..<((block + 1) * step)].reduce(0, +) / Double(step) }
        let kernel = Int(rate * 10) | 1, half = kernel / 2
        guard coarse.count > Int(8 * rate) else { return (0, 0, 0, 0, 0) }
        let steady = coarse.indices.map { index -> Double in
            let around = ((index - half)...(index + half)).reduce(0.0) { $0 + coarse[min(max($1, 0), coarse.count - 1)] } / Double(kernel)
            return min(6, max(-6, coarse[index] - around))
        }
        guard MorningModel.deviation(steady[...]) >= 1e-6 else { return (0, 0, 0, 0, 0) }
        let match = { (lag: Int) in (0..<(steady.count - lag)).reduce(0.0) { $0 + steady[$1] * steady[$1 + lag] } }
        let whole = match(0)
        var best = Int(2 * rate), strength = -Double.infinity
        for lag in Int(2 * rate)..<Int(8 * rate) {
            let value = match(lag) / whole
            if value > strength { strength = value; best = lag }
        }
        let peaks = [1, 2, 3].compactMap { multiple -> Double? in
            let lag = multiple * best
            return lag < steady.count ? match(lag) / whole : nil
        }
        let peakSD = peaks.count >= 2 ? MorningModel.deviation(peaks[...]) : 0.0
        let count = steady.count
        let windowed = steady.indices.map { index in
            steady[index] * (0.5 - 0.5 * cos(2 * Double.pi * Double(index) / Double(count - 1)))
        }
        var resp: [Double] = []
        for bin in 0...(count / 2) {
            let hz = Double(bin) * rate / Double(count)
            guard hz >= 0.12 && hz <= 0.50 else { continue }
            var re = 0.0, im = 0.0
            let stepAngle = 2 * Double.pi * Double(bin) / Double(count)
            for index in 0..<count {
                let angle = stepAngle * Double(index)
                re += windowed[index] * cos(angle)
                im -= windowed[index] * sin(angle)
            }
            resp.append(re * re + im * im + 1e-12)
        }
        guard !resp.isEmpty else { return (strength, Double(best) / rate, peakSD, 1.0, 1.0) }
        let total = resp.reduce(0, +)
        let peakIndex = resp.indices.max { resp[$0] < resp[$1] } ?? 0
        let h1 = resp[max(0, peakIndex - 1)...min(resp.count - 1, peakIndex + 1)].reduce(0, +)
        let rrvDisp = 1.0 - h1 / total
        let entropy = -resp.reduce(0.0) { sum, power in
            let p = power / total
            return sum + p * log(p + 1e-12)
        } / log(Double(resp.count) + 1e-12)
        return (strength, Double(best) / rate, peakSD, rrvDisp, entropy)
    }
}
