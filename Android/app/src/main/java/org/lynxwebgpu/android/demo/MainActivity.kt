package org.lynxwebgpu.android.demo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import org.lynxwebgpu.android.demo.ui.theme.LynxWebGPUDemoTheme

/**
 * The scene list. Launching with a scene name skips it (for screenshot automation):
 *
 *     adb shell am start -n org.lynxwebgpu.android.demo/.MainActivity --es demo wgsl
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        DemoScene.named(intent.getStringExtra(DemoActivity.EXTRA_DEMO))?.let { scene ->
            // Carry the other launch extras (cardTilt, altMode) across with it.
            startActivity(DemoActivity.intent(this, scene).putExtras(intent))
            finish()
            return
        }

        enableEdgeToEdge()
        setContent {
            LynxWebGPUDemoTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    SceneList(innerPadding) { scene -> startActivity(DemoActivity.intent(this, scene)) }
                }
            }
        }
    }
}

@Composable
private fun SceneList(padding: PaddingValues, onSelect: (DemoScene) -> Unit) {
    LazyColumn(modifier = Modifier.fillMaxSize(), contentPadding = padding) {
        items(DemoScene.entries) { scene ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { onSelect(scene) }
                    .padding(horizontal = 20.dp, vertical = 14.dp)
            ) {
                Text(scene.title, style = MaterialTheme.typography.titleMedium)
                Text(
                    scene.subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            HorizontalDivider()
        }
    }
}
