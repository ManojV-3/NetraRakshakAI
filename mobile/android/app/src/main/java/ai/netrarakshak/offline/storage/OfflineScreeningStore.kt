package ai.netrarakshak.offline.storage

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import org.json.JSONObject
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * App-private encrypted storage under `context.filesDir/offline_vault/` using Android KeyStore AES-256-GCM.
 * Never stores patient names or retinal images in public shared directories or external SD storage.
 */
class OfflineScreeningStore(private val context: Context) {
    private val vaultDir: File = File(context.filesDir, "offline_vault").apply { mkdirs() }
    private val keyAlias = "netrarakshak_vault_aes256"

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = ks.getKey(keyAlias, null) as? SecretKey
        if (existing != null) return existing

        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        gen.init(
            KeyGenParameterSpec.Builder(
                keyAlias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
        )
        return gen.generateKey()
    }

    fun writeEncryptedBytes(relName: String, plain: ByteArray): File {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
        val iv = cipher.iv // 12-byte random IV
        val enc = cipher.doFinal(plain)
        val outFile = File(vaultDir, relName)
        outFile.outputStream().use { os ->
            os.write(iv.size)
            os.write(iv)
            os.write(enc)
        }
        return outFile
    }

    fun readEncryptedBytes(relName: String): ByteArray {
        val inFile = File(vaultDir, relName)
        val raw = inFile.readBytes()
        val ivLen = raw[0].toInt() and 0xFF
        val iv = raw.copyOfRange(1, 1 + ivLen)
        val body = raw.copyOfRange(1 + ivLen, raw.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(128, iv))
        return cipher.doFinal(body)
    }

    fun saveScreeningMetadata(localId: String, payload: JSONObject) {
        writeEncryptedBytes("${localId}.meta.enc", payload.toString().toByteArray(Charsets.UTF_8))
    }

    fun deleteLocalRecordAfterVerifiedSync(localId: String) {
        File(vaultDir, "${localId}.meta.enc").delete()
        File(vaultDir, "${localId}_os.img.enc").delete()
        File(vaultDir, "${localId}_od.img.enc").delete()
    }
}
