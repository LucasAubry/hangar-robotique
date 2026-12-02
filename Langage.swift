import Foundation
import FoundationModels

struct Request: Decodable {
    let notes: String?
    let notesOnly: Bool?
    let text: String
    let images: [String]
    let cubes: [String]
    let lessons: [String]
}

typealias Schema = DynamicGenerationSchema
let string = Schema(type: String.self)
let skills = [
    "Observer ou identifier ce qui est visible":"inspect",
    "Soulever un objet et le tenir dans la pince":"grasp",
    "Déplacer un objet sur la table, sans destination précisée":"displace",
    "Optimiser une distance finale sur le plateau : rapprocher ou éloigner un objet par rapport à un repère":"optimize",
    "Ouvrir la pince et écarter ses doigts":"open",
    "Fermer la pince et rapprocher ses doigts":"close",
    "Monter le bras":"up", "Descendre le bras":"down",
    "Avancer le bras":"out", "Reculer le bras":"back",
    "Tourner la base à gauche":"left", "Tourner la base à droite":"right",
    "Tourner le poignet à gauche":"rollLeft", "Tourner le poignet à droite":"rollRight",
    "Exécuter une leçon enregistrée":"lesson",
    "Ne rien exécuter (interdiction, ambiguïté ou action indisponible)":"unsupported"
]
let objects = ["aucun":"none", "cube bleu":"blue_cube", "cube rouge":"red_cube",
               "le cube sans couleur précisée":"any_cube", "balle ou boule":"ball", "autre objet":"other"]
let object = Schema(name: "Objet", anyOf: objects.keys.sorted())

func decisionSchema() throws -> GenerationSchema {
    let skill = Schema(name: "Geste", anyOf: skills.keys.sorted())
    return try GenerationSchema(root: Schema(name: "Decision", properties: [
        .init(name: "skill", description: "Requested skill. inspect for a visual question. unsupported if ambiguous or impossible.", schema: skill),
        .init(name: "target", description: "Requested object, even when unseen. any_cube only for an unspecified cube or an unambiguous reference to the sole observed cube. none for a general inventory or a bare motor movement.", schema: object),
        .init(name: "avoid", description: "Seulement l’objet expressément interdit de contact. Omettre entièrement si aucune contrainte.", schema: object, isOptional: true),
        .init(name: "lesson", description: "Exact saved lesson name only when selected, otherwise empty.", schema: string, isOptional: true),
        .init(name: "clarification", description: "Brief French explanation of an unsupported request, otherwise empty.", schema: string, isOptional: true)
    ]), dependencies: [])
}

@main
struct Langage {
    static func main() async {
        do {
            let input = try JSONDecoder().decode(Request.self, from: FileHandle.standardInput.readDataToEndOfFile())
            let model = SystemLanguageModel.default
            guard model.isAvailable && model.capabilities.contains(.vision) else {
                throw NSError(domain: "Atelier", code: 1, userInfo: [NSLocalizedDescriptionKey:"Active Apple Intelligence sur un Mac compatible avec le modèle visuel local."])
            }
            let options = GenerationOptions(samplingMode: .greedy)
            var adjustments = [String:String]()
            if let notes = input.notes, !notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let settings = [
                    "ouvrir davantage la pince pendant l’approche": ("opening","wide"),
                    "resserrer davantage les doigts pendant la prise": ("closing","tight"),
                    "serrer moins fort pendant la prise": ("closing","loose"),
                    "ralentir les mouvements de manipulation": ("speed","slow"),
                    "chercher en priorité à gauche du robot": ("search","left"),
                    "chercher en priorité à droite du robot": ("search","right"),
                    "chercher en priorité devant le robot": ("search","front")
                ]
                let unknown = "autre indication ou indication incompatible"
                let schema = try GenerationSchema(root: Schema(name: "Indication", properties: [
                    .init(name:"setting", description:"Le réglage explicitement demandé dans cette indication.", schema:Schema(name:"Choix",anyOf:settings.keys.sorted()+[unknown]))
                ]), dependencies:[])
                let tutor = LanguageModelSession(model:model,instructions:"""
                Traduis chaque indication de l’utilisateur en un seul réglage explicitement demandé. N’invente pas de réglage implicite ni d’étape logique. Une indication sur la position de la cible détermine le côté à explorer en premier. Si elle demande une capacité absente, une valeur numérique précise ou une autre tâche, choisis « autre indication ou indication incompatible ».
                """)
                let segments = notes.replacingOccurrences(of:#"(?i)\s+(?:et puis|et|puis)\s+|[;,.!\n]+"#,with:"\n",options:.regularExpression)
                    .split(separator:"\n").map { $0.trimmingCharacters(in:.whitespaces) }.filter { !$0.isEmpty }
                guard !segments.isEmpty && segments.count<=12 else {
                    throw NSError(domain:"Atelier",code:2,userInfo:[NSLocalizedDescriptionKey:"Donne entre une et douze indications courtes."])
                }
                for segment in segments {
                    let result = try await tutor.respond(to:"Indication à traduire : «"+segment+"»", schema:schema, options:options)
                    let reading = try JSONDecoder().decode([String:String].self,from:Data(result.content.jsonString.utf8))
                    guard let (axis,value)=settings[reading["setting"] ?? ""] else {
                        throw NSError(domain:"Atelier",code:2,userInfo:[NSLocalizedDescriptionKey:"Indication non applicable : «"+segment+"». Les réglages disponibles concernent la recherche, la vitesse, l’ouverture et le serrage."])
                    }
                    if let prior=adjustments[axis], prior != value {
                        throw NSError(domain:"Atelier",code:2,userInfo:[NSLocalizedDescriptionKey:"Deux indications demandent des réglages opposés."])
                    }
                    adjustments[axis]=value
                }
            }
            if input.notesOnly == true {
                FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:["adjustments":adjustments]))
                return
            }
            // Confirmed cubes come from multi-view RGB geometry. Each additional
            // crop represents one tracked tabletop feature, independently of the request.
            var entries = input.cubes
            for path in input.images {
                let vision = LanguageModelSession(model: model, instructions: """
                Décris en français uniquement la forme géométrique visible et la couleur de cet élément isolé. Si la surface est uniforme, reste au niveau de la forme (ronde, cubique, allongée, irrégulière). Ne déduis pas une identité précise, une matière ou un usage sur la base de la couleur. Deux à huit mots.
                """)
                let reading = try await vision.respond(options: options) {
                    Attachment(imageURL: URL(fileURLWithPath: path))
                    "Forme et couleur visibles ?"
                }
                entries.append("identification possible : "+reading.content)
            }
            let observation = entries.isEmpty ? "Aucun objet distingué dans les vues examinées." : entries.joined(separator: " · ")
            let analyst = LanguageModelSession(model: model, instructions: """
            Reformule exactement la consigne adressée au robot, en français grammatical. Extrais le geste principal demandé, la cible de ce geste avec sa couleur et la destination demandée (toi désigne le robot), et séparément tout objet dont le contact est interdit. Ne propose aucune action de remplacement. Pour une interdiction du geste lui-même écris « ne rien faire ». Ne suppose pas qu’un objet mentionné existe réellement. N’ajoute aucun objet ni contrainte. Réponds brièvement.
            """)
            let meaning = try await analyst.respond(to: input.text, options: options)
            let session = LanguageModelSession(model: model, instructions: """
            Analyse le sens de la demande d’un utilisateur francophone. Tu disposes d’un catalogue fini de compétences motrices. Sélectionne seulement une compétence qui accomplit effectivement toute la demande. Un superlatif spatial ou une direction relative à un repère demande d’optimiser une distance. Les fautes de frappe ne changent pas le sens. Un exemple de compétence impossible est préparer une boisson. Une négation du geste principal signifie qu’il ne faut rien exécuter. Ne transforme pas une autre tâche en déplacement du cube. Décoller du plateau ou tenir en l’air demande de soulever. Changer de place sur la surface demande un déplacement horizontal. Une demande sur la position des doigts concerne la pince elle-même et ne vise aucun objet. Un objet à protéger est seulement celui pour lequel un contact est interdit. Transcris même une cible qui pourrait être absente. La caméra vérifiera sa présence séparément.
            """)
            let response = try await session.respond(to: """
            Analyse sémantique : \(meaning.content)
            Objets confirmés dans la scène : \(input.cubes)
            Leçons personnelles : \(input.lessons)
            Consigne de l’utilisateur : \(input.text)
            """, schema: try decisionSchema(), options: options)
            var decision = try JSONSerialization.jsonObject(with: Data(response.content.jsonString.utf8)) as? [String:Any] ?? [:]
            let optimizer = "Optimiser une distance finale sur le plateau : rapprocher ou éloigner un objet par rapport à un repère"
            let refusal = "Ne rien exécuter (interdiction, ambiguïté ou action indisponible)"
            var proposed = decision["skill"] as? String ?? ""
            var target = decision["target"] as? String ?? "aucun"
            var criterion = ""
            let compiler = LanguageModelSession(model: model, instructions: """
            You interpret French requests to a tabletop robot, including typos and omitted words. Return a short symbolic expression only.
            Q: ramène le bloc vers ton socle
            A: MIN ROBOT
            Q: mets-le le plus loin de toi que tu peux
            A: MAX ROBOT
            Q: déplace-le le moins possible par rapport à son point de départ
            A: MIN START
            Q: augmente la distance entre le cube et son emplacement initial
            A: MAX START
            Q: attrape le cube bleu
            A: OTHER
            Q: ne rapproche pas le cube
            A: OTHER
            Q: mets le cube à sept centimètres du robot
            A: OTHER
            Q: pose le cube près de ma tasse
            A: OTHER
            Q: qu’est-ce que tu vois près de toi ?
            A: OTHER
            ROBOT = you, the robot; START = the initial location of the target cube. Return OTHER if the task is a question, a prohibition, a numeric target, a different reference, or a different task. Do not select any distance unless the request asks to increase or decrease it.
            """)
            let compiled = try await compiler.respond(to: "Q: "+input.text+"\nA:", options: options)
            let tokens = compiled.content.uppercased().split(whereSeparator: { $0.isWhitespace }).map(String.init)
            let words = input.text.folding(options: [.diacriticInsensitive,.caseInsensitive], locale: Locale(identifier: "fr"))
            func mentions(_ pattern: String) -> Bool { words.range(of: pattern, options: .regularExpression) != nil }
            let robotMentioned = mentions(#"\b(toi|robot|socle|base|pied du bras|ton bras)\b"#)
            let numericDistance = mentions(#"\b(mm|cm|dm|m|millimetres?|centimetres?|metres?)\b|[0-9]\s*(mm|cm|dm|m)\b"#)
            let forbidden = mentions(#"\b(ne|n[’'])\s*(?!(?:pas )?(?:touch|heurt))[^,;.!?]*(?:pas|jamais)\b"#)
            var spec: [String:String]?
            if tokens.count == 2, let direction = ["MIN":"min","MAX":"max"][tokens[0]],
               let anchor = ["ROBOT":"robot_base","START":"start"][tokens[1]],
               (anchor != "robot_base" || robotMentioned) {
                spec = ["metric":"distance_xy","direction":direction,"reference":anchor]
            }
            if let obj = spec, skills[proposed] != "inspect" && !numericDistance && !forbidden {
                proposed = optimizer
                if target == "aucun" && input.cubes.count == 1 && input.cubes[0].hasPrefix("cube ") {
                    target = "le cube sans couleur précisée"
                }
                criterion = (obj["direction"] == "min" ? "Rendre aussi petite que possible" : "Rendre aussi grande que possible")
                    + " la distance entre l’objet et " + (obj["reference"] == "robot_base" ? "la base du robot" : "sa propre position de départ")
                decision["objective"] = obj
            } else if proposed == optimizer || ((numericDistance || forbidden) && skills[proposed] != "inspect") ||
                      (tokens.count == 2 && tokens[1] == "ROBOT" && !robotMentioned && skills[proposed] != "inspect") {
                proposed = refusal
                decision["clarification"] = "Précise l’objectif et son repère. Je peux comparer des distances finales sur le plateau."
            }
            decision["skill"] = proposed
            decision["target"] = target
            let constraints = LanguageModelSession(model: model, instructions: """
            Repère uniquement la contrainte de NON-CONTACT dans le texte original. Si et seulement si la personne demande de laisser un objet tranquille ou de ne pas le toucher, recopie MOT POUR MOT toute l’expression qui l’indique. Sinon réponds uniquement AUCUNE. La cible à saisir n’est pas un obstacle. Une consigne simple de prise ou de déplacement ne contient aucune contrainte de non-contact.
            """)
            let evidence = try await constraints.respond(to: "TEXTE À ANALYSER : «"+input.text+"». Extrait littéral de la contrainte de non-contact, ou AUCUNE ?", options: options).content
                .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "«»\". ")))
            let proposedAvoid = decision["avoid"] as? String ?? "aucun"
            let quoted = !evidence.isEmpty && input.text.localizedCaseInsensitiveContains(evidence)
            let separateObstacle = proposedAvoid != "aucun" && proposedAvoid != target && target != "le cube sans couleur précisée"
            let avoid: String
            let explicitName = ["cube rouge":"rouge","cube bleu":"bleu","balle ou boule":"balle"][proposedAvoid]
            if separateObstacle, let name = explicitName, input.text.localizedCaseInsensitiveContains(name) {
                avoid = proposedAvoid
            } else if evidence.uppercased().hasPrefix("AUCUN") {
                avoid = "aucun"
            } else if separateObstacle || quoted {
                avoid = proposedAvoid == "aucun" ? "autre objet" : proposedAvoid
            } else {
                avoid = proposedAvoid
            }
            decision["avoid"] = avoid
            // Check the grounded action against the original request, independently
            // of the generation that selected it. A mismatch never starts motion.
            let missingTarget = ["cube rouge","cube bleu","balle ou boule"].contains(target) && !input.cubes.contains(target)
            if let key = skills[proposed], key != "inspect" && key != "unsupported" && !missingTarget {
                let grounded = objects[target] == "any_cube" && input.cubes.count == 1 ? input.cubes[0] : target
                let review = LanguageModelSession(model: model, instructions: """
                Compare le geste proposé à la consigne originale. Accepte si le geste, sa cible et les contraintes accomplissent la demande. Accepte les synonymes et les fautes. Refuse si la demande interdit le geste, si un objectif ou une contrainte a été perdu, ou si on propose une action différente à la place. Un objet à laisser tranquille peut être hors champ. Juge le sens et non la faisabilité. Réponds uniquement OUI ou NON.
                """)
                var description = proposed
                if grounded != "aucun" { description += " ; cible : "+grounded }
                if avoid != "aucun" { description += " ; en évitant : "+avoid }
                if key == "lesson" { description += " ; leçon : "+(decision["lesson"] as? String ?? "") }
                let check: String
                if ["grasp","displace","optimize","lesson"].contains(key) {
                    check = """
                    Demande : \(input.text)
                    Geste prévu : \(criterion.isEmpty ? proposed : criterion)
                    Cible : \(grounded)
                    Objet à ne pas toucher : \(avoid)
                    Nom de la leçon : \(decision["lesson"] as? String ?? "")
                    """
                } else {
                    check = "Demande originale : "+input.text+"\nTraduction proposée : "+description+"\nLa traduction est-elle fidèle ?"
                }
                let verdict = try await review.respond(to: check, options: options)
                if !verdict.content.trimmingCharacters(in: .whitespacesAndNewlines).uppercased().hasPrefix("OUI") {
                    decision["skill"] = "Ne rien exécuter (interdiction, ambiguïté ou action indisponible)"
                    decision["clarification"] = "Je ne peux pas relier toute la consigne à un geste disponible. Peux-tu préciser ?"
                }
            }
            decision["skill"] = skills[decision["skill"] as? String ?? ""] ?? "unsupported"
            decision["target"] = objects[decision["target"] as? String ?? ""] ?? "none"
            decision["avoid"] = objects[decision["avoid"] as? String ?? ""] ?? "none"
            decision["lesson"] = decision["lesson"] ?? ""
            decision["clarification"] = decision["clarification"] ?? ""
            decision["adjustments"] = adjustments
            decision["observation"] = observation
            FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: decision))
        } catch {
            FileHandle.standardError.write(Data(error.localizedDescription.utf8))
            exit(1)
        }
    }
}
