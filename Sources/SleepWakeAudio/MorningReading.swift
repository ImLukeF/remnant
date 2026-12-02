#if canImport(AVFAudio)
import AVFAudio
import Foundation
import SleepWakeKit

/// Reads a finished night's saved sound again with the morning model.
public enum MorningReading {
    public enum Failure: LocalizedError, Sendable {
        case tooShort(epochs: Int, required: Int)
        case unsupportedAudioFormat(sampleRate: Int, channels: Int)
        case insufficientAudioCoverage(covered: Int, required: Int)

        public var errorDescription: String? {
            switch self {
            case .tooShort(let epochs, let required):
                "Night is too short (\(epochs / 2)m recorded, need at least \(required / 2)m)."
            case .unsupportedAudioFormat(let rate, let channels):
                "Unsupported audio format (\(rate) Hz, \(channels) ch)."
            case .insufficientAudioCoverage(let covered, let required):
                "Saved audio only covered \(covered / 2)m (need at least \(required / 2)m)."
            }
        }
    }

    public static func read(audio url: URL, night: SleepNight, model: MorningModel = .shipped,
                            progress: (Double) -> Void = { _ in }) throws -> SleepNight.Morning? {
        guard night.observations.count >= MorningModel.minimumEpochs else {
            throw Failure.tooShort(epochs: night.observations.count, required: MorningModel.minimumEpochs)
        }
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard Int(format.sampleRate) == MorningSound.sampleRate, format.channelCount == 1,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 262_144) else {
            throw Failure.unsupportedAudioFormat(sampleRate: Int(format.sampleRate), channels: Int(format.channelCount))
        }
        var sound = MorningSound()
        let totalLength = Double(max(file.length, 1))
        while file.framePosition < file.length {
            try file.read(into: buffer)
            guard buffer.frameLength > 0, let samples = buffer.floatChannelData?[0] else { break }
            sound.append(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
            // Reserve 0...0.85 for audio spectral pass and 0.85...1.0 for staging + snoring inference
            progress(0.85 * Double(file.framePosition) / totalLength)
        }
        let result = read(sound: sound, night: night, model: model)
        progress(1.0)
        guard let result else {
            let origin = audioOrigin(for: night)
            let covered = sound.rows(starts: night.observations.map { max(0, $0.start.timeIntervalSince(origin)) }).compactMap(\.self).count
            throw Failure.insufficientAudioCoverage(covered: covered, required: MorningModel.minimumEpochs)
        }
        return result
    }

    /// Same reading from sound features already built while the night was recorded.
    public static func read(sound: MorningSound, night: SleepNight, model: MorningModel = .shipped) -> SleepNight.Morning? {
        guard night.observations.count >= MorningModel.minimumEpochs else { return nil }
        let origin = audioOrigin(for: night)
        let rows = sound.rows(starts: night.observations.map { max(0, $0.start.timeIntervalSince(origin)) })
        let covered = rows.compactMap(\.self)
        guard covered.count >= MorningModel.minimumEpochs else { return nil }
        var stages = model.stages(covered).makeIterator()
        var snoring = SnoreModel.shipped.chances(covered).makeIterator()
        return .init(modelID: model.identifier, stages: rows.map { $0 == nil ? nil : stages.next() },
                     snoring: rows.map { $0 == nil ? nil : snoring.next() })
    }

    /// Aligns `audio.caf` with observation 0 when `night.started` was stamped a few milliseconds after the first audio packet.
    private static func audioOrigin(for night: SleepNight) -> Date {
        if let first = night.observations.first?.start, first < night.started {
            return first
        }
        return night.started
    }
}
#endif
