import Foundation

/// Reads snoring from the same half-minute rows as the morning model. Trained on sleep-lab snore labels; it adds each
/// row's raw above-quiet levels so a quiet night stays quiet instead of being scaled up to its own loudest moments.
public struct SnoreModel: Decodable, Sendable {
    public let identifier: String
    let coefficients: [Double]
    let intercept: Double
    /// A half-minute counts as snoring at or above this chance.
    public let threshold: Double

    public static let shipped = try! JSONDecoder().decode(SnoreModel.self, from: Data(SnoreModelData.json.utf8))

    /// The chance of snoring for each half-minute, from `MorningSound.rows`.
    public func chances(_ rows: [[Double]]) -> [Double] {
        let context = MorningModel.context(rows)
        return rows.indices.map { row in
            let near = rows[max(0, row - 5)...min(rows.count - 1, row + 5)]
            let average = rows[row].indices.map { column in near.reduce(0) { $0 + $1[column] } / Double(near.count) }
            let features = context[row] + rows[row] + average
            let score = zip(coefficients, features).reduce(intercept) { $0 + $1.0 * $1.1 }
            return 1 / (1 + exp(-score))
        }
    }
}
