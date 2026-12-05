import Capacitor
import Foundation
import onnxruntime_objc

/// Native separation engine for the iPhone/iPad app; the same JavaScript API as the Android plugin.
/// The web layer writes raw float32 audio to the cache folder, this plugin runs the MDX model with onnxruntime and
/// writes the result back as a file. Models are downloaded on demand into Application Support (not backed up).
@objc(NyxEnginePlugin)
public class NyxEnginePlugin: CAPPlugin, CAPBridgedPlugin, URLSessionDownloadDelegate {
    public let identifier = "NyxEnginePlugin"
    public let jsName = "NyxEngine"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "modelStatus", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "downloadModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "cancelDownload", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "separate", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "cancelSeparate", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "deviceInfo", returnType: CAPPluginReturnPromise),
    ]

    private let work = DispatchQueue(label: "app.nyxora.engine", qos: .userInitiated)
    private var cancelSeparateFlag = false
    private var env: ORTEnv?
    private var session: ORTSession?
    private var sessionPath: String?

    // download state
    private var downloadSession: URLSession?
    private var downloadTask: URLSessionDownloadTask?
    private var downloadCall: CAPPluginCall?
    private var downloadTarget: URL?
    private var downloadBytes: Int64 = 0
    private var lastProgress = Date.distantPast

    private func modelDir() throws -> URL {
        var dir = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? dir.setResourceValues(values)
        return dir
    }

    private func safeName(_ name: String?) throws -> String {
        guard let n = name, !n.isEmpty, n.range(of: "^[A-Za-z0-9._-]+$", options: .regularExpression) != nil else {
            throw MdxCore.BadInput(description: "invalid model name")
        }
        return n
    }

    private func fileURL(_ s: String?) -> URL? {
        guard let s = s else { return nil }
        if s.hasPrefix("file:") { return URL(string: s) }
        return URL(fileURLWithPath: s)
    }

    @objc func modelStatus(_ call: CAPPluginCall) {
        do {
            let f = try modelDir().appendingPathComponent(try safeName(call.getString("file")))
            let want = Int64(call.getDouble("bytes") ?? 0)
            let size = (try? FileManager.default.attributesOfItem(atPath: f.path))?[.size] as? Int64
            call.resolve(["installed": size != nil && (want <= 0 || size == want), "path": f.path])
        } catch { call.reject("\(error)") }
    }

    @objc func downloadModel(_ call: CAPPluginCall) {
        guard let urlString = call.getString("url"), urlString.hasPrefix("https://github.com/"), let url = URL(string: urlString) else {
            call.reject("models are only downloaded from GitHub"); return
        }
        do {
            downloadTarget = try modelDir().appendingPathComponent(try safeName(call.getString("file")))
        } catch { call.reject("\(error)"); return }
        downloadBytes = Int64(call.getDouble("bytes") ?? 0)
        downloadCall = call
        call.keepAlive = true
        let s = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        downloadSession = s
        downloadTask = s.downloadTask(with: url)
        downloadTask?.resume()
    }

    public func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                           totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        if Date().timeIntervalSince(lastProgress) < 0.25 { return }
        lastProgress = Date()
        let total = downloadBytes > 0 ? downloadBytes : max(totalBytesExpectedToWrite, 1)
        notifyListeners("modelProgress", data: ["received": totalBytesWritten, "percent": min(100, totalBytesWritten * 100 / total)])
    }

    public func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let call = downloadCall, let target = downloadTarget else { return }
        do {
            if let http = downloadTask.response as? HTTPURLResponse, http.statusCode != 200 {
                throw MdxCore.BadInput(description: "download failed: HTTP \(http.statusCode)")
            }
            let size = (try FileManager.default.attributesOfItem(atPath: location.path))[.size] as? Int64 ?? 0
            if downloadBytes > 0 && size != downloadBytes {
                throw MdxCore.BadInput(description: "download incomplete (\(size) of \(downloadBytes) bytes)")
            }
            // check the file loads before declaring it installed
            let staged = target.appendingPathExtension("part")
            try? FileManager.default.removeItem(at: staged)
            try FileManager.default.moveItem(at: location, to: staged)
            _ = try ORTSession(env: try ORTEnv(loggingLevel: .warning), modelPath: staged.path, sessionOptions: try ORTSessionOptions())
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.moveItem(at: staged, to: target)
            call.resolve(["path": target.path])
        } catch {
            call.reject("\(error)")
        }
        finishDownload()
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error = error, let call = downloadCall else { return }
        call.reject((error as NSError).code == NSURLErrorCancelled ? "cancelled" : error.localizedDescription)
        finishDownload()
    }

    private func finishDownload() {
        downloadCall?.keepAlive = false
        if let c = downloadCall { bridge?.releaseCall(c) }
        downloadCall = nil
        downloadSession?.finishTasksAndInvalidate()
        downloadSession = nil
        downloadTask = nil
    }

    @objc func cancelDownload(_ call: CAPPluginCall) {
        downloadTask?.cancel()
        call.resolve()
    }

    private func loadSession(_ path: String) throws -> ORTSession {
        if let s = session, sessionPath == path { return s }
        let e = try env ?? ORTEnv(loggingLevel: .warning)
        env = e
        let opts = try ORTSessionOptions()
        try opts.setIntraOpNumThreads(Int32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))))
        try opts.setGraphOptimizationLevel(.all)
        let s = try ORTSession(env: e, modelPath: path, sessionOptions: opts)
        session = s
        sessionPath = path
        return s
    }

    @objc func separate(_ call: CAPPluginCall) {
        cancelSeparateFlag = false
        work.async { [weak self] in
            guard let self = self else { return }
            do {
                guard let input = self.fileURL(call.getString("input")), let output = self.fileURL(call.getString("output")) else {
                    throw MdxCore.BadInput(description: "missing input or output")
                }
                let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].resolvingSymlinksInPath().path
                guard input.resolvingSymlinksInPath().path.hasPrefix(caches), output.resolvingSymlinksInPath().path.hasPrefix(caches) else {
                    throw MdxCore.BadInput(description: "audio files must be in the app cache")
                }
                let model = try self.modelDir().appendingPathComponent(try self.safeName(call.getString("model")))
                guard FileManager.default.fileExists(atPath: model.path) else { throw MdxCore.BadInput(description: "model is not installed") }
                let frames = Int(call.getDouble("frames") ?? 0)
                let nFft = call.getInt("nFft") ?? 7680, hop = call.getInt("hop") ?? 1024
                let dimF = call.getInt("dimF") ?? 3072, dimT = call.getInt("dimT") ?? 256
                let overlap = call.getDouble("overlap") ?? 0.25
                let s = try self.loadSession(model.path)
                guard let inName = try s.inputNames().first, let outName = try s.outputNames().first else {
                    throw MdxCore.BadInput(description: "model has no inputs")
                }
                let shape: [NSNumber] = [1, 4, NSNumber(value: dimF), NSNumber(value: dimT)]
                let start = Date()
                try MdxCore(nFft: nFft, hop: hop, dimF: dimF, dimT: dimT).separate(
                    input: input, output: output, frames: frames, overlap: overlap,
                    model: { input in
                        let data = input.withUnsafeBufferPointer { NSMutableData(bytes: $0.baseAddress!, length: $0.count * 4) }
                        let tensor = try ORTValue(tensorData: data, elementType: .float, shape: shape)
                        let outputs = try s.run(withInputs: [inName: tensor], outputNames: [outName], runOptions: nil)
                        guard let value = outputs[outName] else { throw MdxCore.BadInput(description: "model returned nothing") }
                        let out = try value.tensorData() as Data
                        return out.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    },
                    progress: { done, total in
                        self.notifyListeners("mdxProgress", data: ["fraction": Double(done) / Double(total), "message": "chunk \(done)/\(total)"])
                    },
                    cancelled: { self.cancelSeparateFlag })
                call.resolve([
                    "output": output.absoluteString,
                    "seconds": Date().timeIntervalSince(start),
                    "device": "cpu x\(min(4, ProcessInfo.processInfo.activeProcessorCount))",
                ])
            } catch is MdxCore.Cancelled {
                call.reject("cancelled")
            } catch {
                call.reject("\(error)")
            }
        }
    }

    @objc func cancelSeparate(_ call: CAPPluginCall) {
        cancelSeparateFlag = true
        call.resolve()
    }

    @objc func deviceInfo(_ call: CAPPluginCall) {
        var sys = utsname()
        uname(&sys)
        let machine = withUnsafeBytes(of: &sys.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        call.resolve([
            "name": "Apple \(machine)",
            "memoryMb": Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024)),
            "cores": ProcessInfo.processInfo.activeProcessorCount,
            "abi": "arm64",
        ])
    }
}
