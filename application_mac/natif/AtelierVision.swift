import Foundation
import FoundationModels

@main
struct AtelierVision {
    static func main() async throws {
        let paths = try JSONDecoder().decode([String].self, from: FileHandle.standardInput.readDataToEndOfFile())
        let model = SystemLanguageModel.default
        var entries = [String]()
        for path in paths {
            let session = LanguageModelSession(model:model,instructions:"Décris seulement la forme et la couleur visibles dans cette vue isolée du simulateur en deux à huit mots.")
            let result = try await session.respond(options:GenerationOptions(samplingMode:.greedy)) {
                Attachment(imageURL:URL(fileURLWithPath:path))
                "Forme et couleur visibles ?"
            }
            entries.append(result.content)
        }
        FileHandle.standardOutput.write(try JSONEncoder().encode(entries))
    }
}
