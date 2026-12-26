import AVFoundation
import AppKit
import AudioToolbox
import CoreMedia
import CoreAudio
import Darwin
import Foundation
import ScreenCaptureKit

func readAudioStringProperty(_ objectID: AudioObjectID, selector: AudioObjectPropertySelector) -> String? {
    var address = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var value: CFString = "" as CFString
    var size = UInt32(MemoryLayout<CFString>.size)
    let status = withUnsafeMutablePointer(to: &value) { pointer in
        AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, pointer)
    }
    guard status == noErr else { return nil }
    return value as String
}

func listAudioOutputsJSON() -> String {
    var devicesAddress = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDevices,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var devicesSize: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(
        AudioObjectID(kAudioObjectSystemObject), &devicesAddress, 0, nil, &devicesSize
    ) == noErr else { return "{\"outputs\":[],\"current_output_id\":\"\"}" }

    let deviceCount = Int(devicesSize) / MemoryLayout<AudioDeviceID>.size
    guard deviceCount > 0 else { return "{\"outputs\":[],\"current_output_id\":\"\"}" }
    var deviceIDs = [AudioDeviceID](repeating: 0, count: deviceCount)
    let devicesStatus = deviceIDs.withUnsafeMutableBufferPointer { buffer in
        AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &devicesAddress,
            0,
            nil,
            &devicesSize,
            buffer.baseAddress!
        )
    }
    guard devicesStatus == noErr else { return "{\"outputs\":[],\"current_output_id\":\"\"}" }

    var defaultAddress = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var currentID = AudioDeviceID(kAudioObjectUnknown)
    var currentSize = UInt32(MemoryLayout<AudioDeviceID>.size)
    _ = withUnsafeMutablePointer(to: &currentID) { pointer in
        AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &defaultAddress, 0, nil, &currentSize, pointer
        )
    }

    let outputs: [[String: String]] = deviceIDs.compactMap { deviceID in
        var streamAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var streamSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &streamAddress, 0, nil, &streamSize) == noErr,
              streamSize > 0,
              let name = readAudioStringProperty(deviceID, selector: kAudioObjectPropertyName),
              let uid = readAudioStringProperty(deviceID, selector: kAudioDevicePropertyDeviceUID) else {
            return nil
        }
        return ["id": uid, "name": name]
    }
    let currentUID = readAudioStringProperty(currentID, selector: kAudioDevicePropertyDeviceUID) ?? ""
    let result: [String: Any] = ["outputs": outputs, "current_output_id": currentUID]
    guard let data = try? JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]),
          let json = String(data: data, encoding: .utf8) else {
        return "{\"outputs\":[],\"current_output_id\":\"\"}"
    }
    return json
}

final class SystemAudioOutput: NSObject, SCStreamOutput, SCStreamDelegate {
    private let session: URLSession
    private let socket: URLSessionWebSocketTask
    let queue = DispatchQueue(label: "com.vincent.voicebridge.system-audio", qos: .userInitiated)
    private let outputFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: 48_000,
        channels: 2,
        interleaved: true
    )!
    private var converter: AVAudioConverter?
    private var didReportFirstAudioSample = false
    private var didReportFirstPcmPacket = false
    private var didReportConversionError = false
    private let socketErrorLock = NSLock()
    private var didReportSocketError = false

    init(url: URL) {
        session = URLSession(configuration: .default)
        socket = session.webSocketTask(with: url)
        super.init()
    }

    func connect() {
        socket.resume()
        receiveNext()
    }

    func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .audio else { return }
        if !didReportFirstAudioSample {
            didReportFirstAudioSample = true
            let description = CMSampleBufferGetFormatDescription(sampleBuffer)
            let streamDescription = description.flatMap {
                CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee
            }
            let rate = streamDescription?.mSampleRate ?? 0
            let channels = streamDescription?.mChannelsPerFrame ?? 0
            fputs(
                "CAPTURE_INFO: macOS delivered audio samples (\(CMSampleBufferGetNumSamples(sampleBuffer)) frames, \(rate) Hz, \(channels) channels).\n",
                stderr
            )
        }
        guard sampleBuffer.isValid else {
            reportConversionError("macOS delivered an invalid audio sample.")
            return
        }
        guard let data = convert(sampleBuffer), !data.isEmpty else { return }
        if !didReportFirstPcmPacket {
            didReportFirstPcmPacket = true
            fputs("CAPTURE_INFO: Converted the first audio sample to PCM (\(data.count) bytes).\n", stderr)
        }
        socket.send(.data(data)) { [weak self] error in
            guard let error else { return }
            self?.reportSocketError(error)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fputs("CAPTURE_ERROR: Voice Bridge system audio capture stopped: \(error)\n", stderr)
        exit(EXIT_FAILURE)
    }

    private func receiveNext() {
        socket.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .success:
                self.receiveNext()
            case .failure(let error):
                self.reportSocketError(error)
                exit(EXIT_FAILURE)
            }
        }
    }

    private func reportConversionError(_ message: String) {
        guard !didReportConversionError else { return }
        didReportConversionError = true
        fputs("CAPTURE_ERROR: System audio conversion failed: \(message)\n", stderr)
    }

    private func reportSocketError(_ error: Error) {
        socketErrorLock.lock()
        let shouldReport = !didReportSocketError
        didReportSocketError = true
        socketErrorLock.unlock()
        if shouldReport {
            fputs("CAPTURE_ERROR: Voice Bridge audio connection failed: \(error)\n", stderr)
        }
    }

    private func convert(_ sampleBuffer: CMSampleBuffer) -> Data? {
        guard let description = CMSampleBufferGetFormatDescription(sampleBuffer),
              var streamDescription = CMAudioFormatDescriptionGetStreamBasicDescription(description)?.pointee,
              let format = AVAudioFormat(streamDescription: &streamDescription),
              format.sampleRate > 0 else {
            reportConversionError("Could not read the macOS audio format.")
            return nil
        }

        if converter == nil {
            converter = AVAudioConverter(from: format, to: outputFormat)
        }
        guard let converter,
              let input = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))
              ) else {
            reportConversionError("Could not create an audio converter buffer.")
            return nil
        }

        input.frameLength = input.frameCapacity
        let copied = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(input.frameLength),
            into: input.mutableAudioBufferList
        )
        guard copied == noErr else {
            reportConversionError("Could not copy audio samples (OSStatus \(copied)).")
            return nil
        }

        let outputCapacity = AVAudioFrameCount(
            ceil(Double(input.frameLength) * outputFormat.sampleRate / format.sampleRate) + 32
        )
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: outputCapacity) else {
            reportConversionError("Could not create the converted audio buffer.")
            return nil
        }
        var suppliedInput = false
        var conversionError: NSError?
        let status = converter.convert(to: output, error: &conversionError) { _, inputStatus in
            if suppliedInput {
                inputStatus.pointee = .noDataNow
                return nil
            }
            suppliedInput = true
            inputStatus.pointee = .haveData
            return input
        }
        guard conversionError == nil, status != .error else {
            reportConversionError(conversionError?.localizedDescription ?? "The audio converter returned an error.")
            return nil
        }
        let audioBuffer = output.audioBufferList.pointee.mBuffers
        guard let data = audioBuffer.mData, audioBuffer.mDataByteSize > 0 else {
            reportConversionError("The audio converter returned an empty buffer.")
            return nil
        }
        return Data(bytes: data, count: Int(audioBuffer.mDataByteSize))
    }
}

var retainedStream: SCStream?
var retainedAudioOutput: SystemAudioOutput?

func startCapture(webSocketURL: URL) async throws {
    let content = try await SCShareableContent.excludingDesktopWindows(
        false,
        onScreenWindowsOnly: true
    )
    guard let display = content.displays.first else {
        throw NSError(domain: "Voice Bridge", code: 1, userInfo: [NSLocalizedDescriptionKey: "No display is available for audio capture."])
    }

    let parentBundleID = NSRunningApplication(processIdentifier: getppid())?.bundleIdentifier
        ?? "com.vincent.voicebridge"
    let excludedApps = content.applications.filter { $0.bundleIdentifier == parentBundleID }
    let filter = SCContentFilter(
        display: display,
        excludingApplications: excludedApps,
        exceptingWindows: []
    )
    let configuration = SCStreamConfiguration()
    configuration.capturesAudio = true
    configuration.excludesCurrentProcessAudio = true
    configuration.sampleRate = 48_000
    configuration.channelCount = 2
    configuration.width = 2
    configuration.height = 2

    let output = SystemAudioOutput(url: webSocketURL)
    let stream = SCStream(filter: filter, configuration: configuration, delegate: output)
    try stream.addStreamOutput(output, type: .audio, sampleHandlerQueue: output.queue)
    retainedAudioOutput = output
    try await stream.startCapture()
    retainedStream = stream
    output.connect()
    fputs("CAPTURE_INFO: ScreenCaptureKit is running; waiting for audio samples.\n", stderr)
}

if CommandLine.arguments.count > 1, CommandLine.arguments[1] == "--list-outputs" {
    print(listAudioOutputsJSON())
    exit(EXIT_SUCCESS)
}

guard CommandLine.arguments.count > 1,
      let webSocketURL = URL(string: CommandLine.arguments[1]) else {
    fputs("Usage: system-audio-capture ws://127.0.0.1:8765/ws/live-audio?...\n", stderr)
    exit(EXIT_FAILURE)
}

Task {
    do {
        try await startCapture(webSocketURL: webSocketURL)
    } catch {
        fputs("CAPTURE_ERROR: Voice Bridge could not start system audio capture: \(error)\n", stderr)
        exit(EXIT_FAILURE)
    }
}
dispatchMain()
