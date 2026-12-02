import Foundation
import Security
import CryptoKit

func key(create: Bool) throws -> SymmetricKey {
    let identity: [String:Any] = [kSecClass as String:kSecClassGenericPassword,
        kSecAttrService as String:"local.hangar-robotique.chatgpt", kSecAttrAccount as String:"plan-encryption-v1"]
    var query=identity
    query[kSecReturnData as String]=true
    var item: CFTypeRef?
    let status=SecItemCopyMatching(query as CFDictionary,&item)
    if status==errSecSuccess, let bytes=item as? Data, bytes.count==32 {return SymmetricKey(data:bytes)}
    guard status==errSecItemNotFound && create else {throw NSError(domain:NSOSStatusErrorDomain,code:Int(status))}
    var fresh=identity
    let generated=SymmetricKey(size:.bits256)
    fresh[kSecValueData as String]=generated.withUnsafeBytes {Data($0)}
    fresh[kSecAttrAccessible as String]=kSecAttrAccessibleWhenUnlockedThisDeviceOnly
    let saved=SecItemAdd(fresh as CFDictionary,nil)
    if saved==errSecDuplicateItem {return try key(create:false)}
    guard saved==errSecSuccess else {throw NSError(domain:NSOSStatusErrorDomain,code:Int(saved))}
    return generated
}

do {
    let bytes=FileHandle.standardInput.readDataToEndOfFile()
    let content: Data
    switch CommandLine.arguments.last {
    case "seal": content=try AES.GCM.seal(bytes,using:key(create:true)).combined!
    case "open": content=try AES.GCM.open(AES.GCM.SealedBox(combined:bytes),using:key(create:false))
    default: exit(2)
    }
    FileHandle.standardOutput.write(content)
} catch { FileHandle.standardError.write(Data("Trousseau ChatGPT indisponible.".utf8)); exit(1) }
