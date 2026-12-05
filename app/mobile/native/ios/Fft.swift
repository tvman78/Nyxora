import Foundation

/// Mixed-radix complex FFT (radix 4, 2, 3, 5 and a generic fallback), in place.
/// Same algorithm as app/mobile/src/fft.js and the Android Fft.java: the input is permuted once
/// (decimation in time), then butterflies combine from the smallest blocks up. MDX uses n = 7680 = 2^9 * 3 * 5.
final class Fft {
    let n: Int
    private let radices: [Int]
    private var cosT: [Double], sinT: [Double]
    private var perm: [Int]
    private var tr: [Double], ti: [Double]

    init(_ n: Int) {
        self.n = n
        var f: [Int] = []
        var rest = n
        for p in [4, 2, 3, 5] { while rest % p == 0 { f.append(p); rest /= p } }
        var p = 7
        while rest > 1 { while rest % p == 0 { f.append(p); rest /= p }; p += 2 }
        radices = f
        cosT = (0..<n).map { cos(2 * Double.pi * Double($0) / Double(n)) }
        sinT = (0..<n).map { -sin(2 * Double.pi * Double($0) / Double(n)) }
        perm = [Int](repeating: 0, count: n)
        for i in 0..<n {
            var r = i, pos = 0, m = n
            for q in f { m /= q; pos += (r % q) * m; r /= q }
            perm[i] = pos
        }
        tr = [Double](repeating: 0, count: n)
        ti = [Double](repeating: 0, count: n)
    }

    /// Forward (inverse == false) or unscaled inverse transform of re/im (length n), in place.
    func transform(_ re: UnsafeMutablePointer<Double>, _ im: UnsafeMutablePointer<Double>, inverse: Bool) {
        let sg: Double = inverse ? -1 : 1
        let n = self.n
        cosT.withUnsafeBufferPointer { cosB in
        sinT.withUnsafeBufferPointer { sinB in
        perm.withUnsafeBufferPointer { permB in
        tr.withUnsafeMutableBufferPointer { trB in
        ti.withUnsafeMutableBufferPointer { tiB in
            let cs = cosB.baseAddress!, sn = sinB.baseAddress!, pm = permB.baseAddress!
            let t1p = trB.baseAddress!, t2p = tiB.baseAddress!
            for i in 0..<n { t1p[pm[i]] = re[i]; t2p[pm[i]] = im[i] }
            re.update(from: t1p, count: n)
            im.update(from: t2p, count: n)
            var m = 1
            for t in stride(from: radices.count - 1, through: 0, by: -1) {
                let p = radices[t], L = p * m, tw = n / L
                if p == 4 {
                    var b = 0
                    while b < n {
                        for k in 0..<m {
                            let i0 = b + k, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m
                            let w1 = (k * tw) % n, w2 = (2 * k * tw) % n, w3 = (3 * k * tw) % n
                            let c1 = cs[w1], s1 = sg * sn[w1], c2 = cs[w2], s2 = sg * sn[w2], c3 = cs[w3], s3 = sg * sn[w3]
                            let a0r = re[i0], a0i = im[i0]
                            let a1r = re[i1] * c1 - im[i1] * s1, a1i = re[i1] * s1 + im[i1] * c1
                            let a2r = re[i2] * c2 - im[i2] * s2, a2i = re[i2] * s2 + im[i2] * c2
                            let a3r = re[i3] * c3 - im[i3] * s3, a3i = re[i3] * s3 + im[i3] * c3
                            let b0r = a0r + a2r, b0i = a0i + a2i, b1r = a0r - a2r, b1i = a0i - a2i
                            let b2r = a1r + a3r, b2i = a1i + a3i
                            let dr = a1r - a3r, di = a1i - a3i
                            let b3r = sg * di, b3i = -sg * dr
                            re[i0] = b0r + b2r; im[i0] = b0i + b2i
                            re[i2] = b0r - b2r; im[i2] = b0i - b2i
                            re[i1] = b1r + b3r; im[i1] = b1i + b3i
                            re[i3] = b1r - b3r; im[i3] = b1i - b3i
                        }
                        b += L
                    }
                } else if p == 2 {
                    var b = 0
                    while b < n {
                        for k in 0..<m {
                            let i0 = b + k, i1 = i0 + m, w = (k * tw) % n
                            let c = cs[w], s = sg * sn[w]
                            let xr = re[i1] * c - im[i1] * s, xi = re[i1] * s + im[i1] * c
                            re[i1] = re[i0] - xr; im[i1] = im[i0] - xi
                            re[i0] += xr; im[i0] += xi
                        }
                        b += L
                    }
                } else {
                    var yr = [Double](repeating: 0, count: p), yi = [Double](repeating: 0, count: p)
                    let wstep = n / p
                    var b = 0
                    while b < n {
                        for k in 0..<m {
                            for q in 0..<p {
                                let idx = b + k + q * m, w = (q * k * tw) % n
                                let c = cs[w], s = sg * sn[w]
                                yr[q] = re[idx] * c - im[idx] * s; yi[q] = re[idx] * s + im[idx] * c
                            }
                            for s in 0..<p {
                                var ar = 0.0, ai = 0.0
                                for q in 0..<p {
                                    let w = (q * s * wstep) % n
                                    let c = cs[w], snv = sg * sn[w]
                                    ar += yr[q] * c - yi[q] * snv; ai += yr[q] * snv + yi[q] * c
                                }
                                re[b + k + s * m] = ar; im[b + k + s * m] = ai
                            }
                        }
                        b += L
                    }
                }
                m = L
            }
        }}}}}
    }

    static func hannPeriodic(_ n: Int) -> [Double] {
        (0..<n).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n)) }
    }

    static func hannSymmetric(_ n: Int) -> [Double] {
        if n == 1 { return [1] }
        return (0..<n).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n - 1)) }
    }
}
