package com.sweetspot.sentinel50m

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.graphics.Bitmap
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.ByteArrayOutputStream

class PushAlertDispatcher(private val context: Context) {
    private val client = OkHttpClient()
    private val channelId = "sweetspot_50m_alerts"

    init {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(
            NotificationChannel(channelId, "50m Intrusion Alerts", NotificationManager.IMPORTANCE_HIGH)
        )
    }

    fun showLocalNotification(title: String, body: String, snapshot: Bitmap?) {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val builder = NotificationCompat.Builder(context, channelId)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle(title)
            .setContentText(body)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)
        if (snapshot != null) {
            builder.setStyle(NotificationCompat.BigPictureStyle().bigPicture(snapshot))
        }
        nm.notify((System.currentTimeMillis() % 10000).toInt(), builder.build())
    }

    suspend fun sendNtfyPush(server: String, topic: String, title: String, body: String, snapshot: Bitmap?) {
        if (topic.isBlank()) return
        withContext(Dispatchers.IO) {
            val url = "${server.trimEnd('/')}/$topic"
            val reqBuilder = Request.Builder().url(url).header("Title", title).header("Priority", "4")
            if (snapshot != null) {
                val stream = ByteArrayOutputStream()
                snapshot.compress(Bitmap.CompressFormat.JPEG, 82, stream)
                reqBuilder.header("Message", body)
                    .header("Filename", "alert.jpg")
                    .put(stream.toByteArray().toRequestBody("image/jpeg".toMediaType()))
            } else {
                reqBuilder.post(body.toRequestBody("text/plain".toMediaType()))
            }
            client.newCall(reqBuilder.build()).execute().close()
        }
    }
}
