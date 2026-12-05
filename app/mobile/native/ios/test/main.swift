// Checks the iOS separation core on a Mac against the numpy reference (test/mdx_ref.py fake ...): the model is
// replaced by the same fixed linear map (out = 0.5 * in), so every step around the model must match exactly.
// Build: swiftc -O ../Fft.swift ../MdxCore.swift main.swift -o mdxtest
// Usage: ./mdxtest <x.f32> <v.f32> <work dir>
import Foundation

let args = CommandLine.arguments
let x = URL(fileURLWithPath: args[1]), ref = URL(fileURLWithPath: args[2]), work = URL(fileURLWithPath: args[3])
let frames = try Data(contentsOf: x).count / 8
let out = work.appendingPathComponent("swift_v.f32")
let start = Date()
let calls = try MdxCore(nFft: 7680, hop: 1024, dimF: 3072, dimT: 256).separate(
    input: x, output: out, frames: frames, overlap: 0.25,
    model: { $0.map { $0 * 0.5 } },
    progress: { done, total in print("chunk \(done)/\(total)") }, cancelled: { false })
print(String(format: "separated %.1f s in %.1f s (%ld chunks)", Double(frames) / 44100, Date().timeIntervalSince(start), calls))

func floats(_ url: URL) throws -> [Float] {
    let d = try Data(contentsOf: url)
    return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}
let o = try floats(out), r = try floats(ref)
guard o.count == r.count else { print("LENGTH MISMATCH \(o.count) vs \(r.count)"); exit(1) }
var err = 0.0, power = 0.0
for i in 0..<r.count { let d = Double(o[i]) - Double(r[i]); err += d * d; power += Double(r[i]) * Double(r[i]) }
let db = 10 * log10(err / power)
print(String(format: "vocals vs reference: error %.1f dB", db))
if !(db < -100) { print("PARITY FAILED"); exit(1) }
print("PARITY OK")
