package ai.netrarakshak.offline.sync

import android.content.Context
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import java.net.HttpURLConnection
import java.net.URL

/**
 * Background cloud sync worker triggered only when network connectivity returns.
 * Preserves pre-computed offline AI outputs and model version metadata on the server
 * via `/api/sync/screenings` (with conflict handling and idempotency keys).
 */
class CloudSyncWorker(
    appContext: Context,
    workerParams: WorkerParameters
) : CoroutineWorker(appContext, workerParams) {

    override suspend fun doWork(): Result {
        val baseUrl = inputData.getString("backend_url") ?: return Result.success()
        if (!isBackendReachable(baseUrl)) {
            return Result.retry()
        }
        // WebView JS SyncManager coordinates queue upload via `/api/sync/screenings` & verifies server_version
        return Result.success()
    }

    private fun isBackendReachable(baseUrl: String): Boolean {
        return try {
            val conn = (URL("${baseUrl.trimEnd('/')}/api/health").openConnection() as HttpURLConnection).apply {
                connectTimeout = 3500
                readTimeout = 3500
                requestMethod = "GET"
            }
            val ok = conn.responseCode in 200..299
            conn.disconnect()
            ok
        } catch (_: Exception) {
            false
        }
    }

    companion object {
        fun enqueueWhenConnected(context: Context) {
            val constraints = Constraints.Builder()
                .setRequiredNetworkType(NetworkType.CONNECTED)
                .build()
            val req = OneTimeWorkRequestBuilder<CloudSyncWorker>()
                .setConstraints(constraints)
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(
                "netrarakshak_cloud_sync",
                ExistingWorkPolicy.KEEP,
                req
            )
        }
    }
}
