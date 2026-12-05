import Foundation

/// MDX-Net separation, the same maths as app/mobile/src/mdx.js, the Android MdxCore.java and the desktop engine
/// (torch.stft center/reflect, periodic Hann, first 3 bins zeroed, Hann-blended overlapping chunks, input scaled
/// to peak 1.0 and back). Streams: the input file is memory-mapped and finished samples go straight to the output
/// file, so memory stays at a few MB for any song length.
///
/// Files are interleaved stereo float32 little-endian. The output holds the primary stem (vocals).
final class MdxCore {
    struct Cancelled: Error {}
    struct BadInput: Error, CustomStringConvertible { let description: String }

    let nFft: Int, hop: Int, dimF: Int, dimT: Int, chunk: Int
    private let fft: Fft
    private let win: [Double]
    private var wsum: [Double]
    private var re: [Double], im: [Double]
    private var padL: [Double], padR: [Double]
    private var accL: [Double], accR: [Double]

    init(nFft: Int, hop: Int, dimF: Int, dimT: Int) {
        self.nFft = nFft; self.hop = hop; self.dimF = dimF; self.dimT = dimT
        chunk = hop * (dimT - 1)
        fft = Fft(nFft)
        win = Fft.hannPeriodic(nFft)
        re = [Double](repeating: 0, count: nFft)
        im = [Double](repeating: 0, count: nFft)
        padL = [Double](repeating: 0, count: chunk + nFft)
        padR = [Double](repeating: 0, count: chunk + nFft)
        let len = nFft + hop * (dimT - 1)
        wsum = [Double](repeating: 0, count: len)
        for t in 0..<dimT { for i in 0..<nFft { wsum[t * hop + i] += win[i] * win[i] } }
        accL = [Double](repeating: 0, count: len)
        accR = [Double](repeating: 0, count: len)
    }

    /// a, b: left/right (length chunk) -> out [4][dimF][dimT]
    func forward(_ a: [Float], _ b: [Float], _ out: inout [Float]) {
        let half = nFft / 2
        for i in 0..<chunk { padL[half + i] = Double(a[i]); padR[half + i] = Double(b[i]) }
        for i in 1...half {
            padL[half - i] = Double(a[i]); padL[half + chunk - 1 + i] = Double(a[chunk - 1 - i])
            padR[half - i] = Double(b[i]); padR[half + chunk - 1 + i] = Double(b[chunk - 1 - i])
        }
        let plane = dimF * dimT
        for t in 0..<dimT {
            let o = t * hop
            for i in 0..<nFft { re[i] = padL[o + i] * win[i]; im[i] = padR[o + i] * win[i] }
            re.withUnsafeMutableBufferPointer { r in im.withUnsafeMutableBufferPointer { m in
                fft.transform(r.baseAddress!, m.baseAddress!, inverse: false)
            } }
            for k in 0..<dimF {
                let j = k == 0 ? 0 : nFft - k
                let zr = re[k], zi = im[k], wr = re[j], wi = -im[j]
                let idx = k * dimT + t
                out[idx] = Float((zr + wr) / 2)
                out[plane + idx] = Float((zi + wi) / 2)
                out[2 * plane + idx] = Float((zi - wi) / 2)
                out[3 * plane + idx] = Float(-(zr - wr) / 2)
            }
        }
        for c in 0..<4 { for i in (c * plane)..<(c * plane + 3 * dimT) { out[i] = 0 } }
    }

    /// spec [4][dimF][dimT] -> left/right (length chunk)
    func inverse(_ spec: [Float], _ l: inout [Double], _ r: inout [Double]) {
        let plane = dimF * dimT
        for i in 0..<accL.count { accL[i] = 0; accR[i] = 0 }
        for t in 0..<dimT {
            for i in 0..<nFft { re[i] = 0; im[i] = 0 }
            for k in 0..<dimF {
                let idx = k * dimT + t
                let ar = Double(spec[idx]), br = Double(spec[2 * plane + idx])
                let ai = k == 0 ? 0 : Double(spec[plane + idx]), bi = k == 0 ? 0 : Double(spec[3 * plane + idx])
                re[k] += ar - bi; im[k] += ai + br
                if k > 0 { let j = nFft - k; re[j] += ar + bi; im[j] += -ai + br }
            }
            re.withUnsafeMutableBufferPointer { rr in im.withUnsafeMutableBufferPointer { m in
                fft.transform(rr.baseAddress!, m.baseAddress!, inverse: true)
            } }
            let o = t * hop, nf = Double(nFft)
            for i in 0..<nFft { accL[o + i] += re[i] / nf * win[i]; accR[o + i] += im[i] / nf * win[i] }
        }
        let half = nFft / 2
        for i in 0..<chunk {
            let w = wsum[half + i] > 1e-11 ? wsum[half + i] : 1
            l[i] = accL[half + i] / w
            r[i] = accR[half + i] / w
        }
    }

    /// Separate `frames` stereo frames of `input` into `output` (primary stem). Returns the number of model calls.
    @discardableResult
    func separate(input: URL, output: URL, frames: Int, overlap: Double,
                  model: ([Float]) throws -> [Float],
                  progress: ((Int, Int) -> Void)?, cancelled: (() -> Bool)?) throws -> Int {
        let data = try Data(contentsOf: input, options: .alwaysMapped)
        guard data.count >= frames * 8 else { throw BadInput(description: "input is shorter than \(frames) frames") }
        FileManager.default.createFile(atPath: output.path, contents: nil)
        let out = try FileHandle(forWritingTo: output)
        defer { try? out.close() }
        return try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Int in
            let src = raw.bindMemory(to: Float.self)
            return try run(src, frames: frames, out: out, overlap: overlap, model: model, progress: progress, cancelled: cancelled)
        }
    }

    private func run(_ src: UnsafeBufferPointer<Float>, frames n: Int, out: FileHandle, overlap: Double,
                     model: ([Float]) throws -> [Float], progress: ((Int, Int) -> Void)?, cancelled: (() -> Bool)?) throws -> Int {
        var peak: Float = 0
        for i in 0..<(2 * n) { peak = max(peak, abs(src[i])) }
        let gain = peak > 0 ? 1.0 / Double(peak) : 1.0

        let trim = nFft / 2, gen = chunk - 2 * trim
        let pad = gen + trim - (n % gen)
        let total = trim + n + pad
        let step = Int(((1 - overlap) * Double(chunk)).rounded(.down))
        let count = (total + step - 1) / step

        // Ring accumulators: a chunk starting at s covers [s, s + chunk) and starts only increase,
        // so every sample before the current start is final and can be written out.
        let ring = chunk
        var ringL = [Double](repeating: 0, count: ring), ringR = [Double](repeating: 0, count: ring)
        var div = [Double](repeating: 0, count: ring)
        var flushed = 0
        var input = [Float](repeating: 0, count: 4 * dimF * dimT)
        var a = [Float](repeating: 0, count: chunk), b = [Float](repeating: 0, count: chunk)
        var l = [Double](repeating: 0, count: chunk), r = [Double](repeating: 0, count: chunk)
        var buf = [Float]()
        buf.reserveCapacity(2 * 8192)

        func flush() {
            if buf.isEmpty { return }
            buf.withUnsafeBufferPointer { out.write(Data(buffer: $0)) } // little-endian on every Apple device
            buf.removeAll(keepingCapacity: true)
        }
        func emit(upTo end: Int) {
            while flushed < end {
                let k = flushed % ring
                if flushed >= trim && flushed < trim + n {
                    let d = div[k]
                    buf.append(Float((d != 0 ? ringL[k] / d : 0) / gain))
                    buf.append(Float((d != 0 ? ringR[k] / d : 0) / gain))
                    if buf.count >= 2 * 8192 { flush() }
                }
                ringL[k] = 0; ringR[k] = 0; div[k] = 0
                flushed += 1
            }
        }

        for ci in 0..<count {
            if cancelled?() == true { throw Cancelled() }
            let s = ci * step
            let len = min(chunk, total - s)
            emit(upTo: s)
            for i in 0..<chunk {
                let pos = s + i - trim
                if i < len && pos >= 0 && pos < n {
                    a[i] = Float(Double(src[2 * pos]) * gain)
                    b[i] = Float(Double(src[2 * pos + 1]) * gain)
                } else { a[i] = 0; b[i] = 0 }
            }
            forward(a, b, &input)
            let pred = try model(input)
            inverse(pred, &l, &r)
            let w: [Double]? = overlap != 0 ? Fft.hannSymmetric(len) : nil
            for i in 0..<len {
                let wi = w?[i] ?? 1
                let k = (s + i) % ring
                ringL[k] += l[i] * wi; ringR[k] += r[i] * wi; div[k] += wi
            }
            progress?(ci + 1, count)
        }
        emit(upTo: trim + n)
        flush()
        return count
    }
}
