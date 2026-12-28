package com.zatikhoji.ui;

import com.zatikhoji.core.setup.FfmpegDiagnostics;
import com.zatikhoji.core.setup.ModelDownloadService;
import com.zatikhoji.core.setup.ModelRegistry;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.Separator;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.Modality;
import javafx.stage.Stage;
import javafx.stage.Window;

import java.net.URL;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * First-run Setup & Compatibility Wizard for downloading version-verified EmbeddingGemma 2
 * ONNX models and verifying/installing FFmpeg.
 */
public class SetupDialog {

    private final Stage stage = new Stage();
    private final Path modelsDir;
    private final Runnable onSetupCompleted;
    private final ExecutorService worker = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "zati-khoji-setup-worker");
        t.setDaemon(true);
        return t;
    });
    private final AtomicBoolean cancelDownload = new AtomicBoolean(false);
    private final AtomicBoolean modelsChanged = new AtomicBoolean(false);

    private final Label modelStatusLabel = new Label("Checking local AI models...");
    private final CheckBox textCheckBox = new CheckBox("Text + Code Encoder (Required, ~198 MB)");
    private final CheckBox visionCheckBox = new CheckBox("Vision Encoder — Images, Scanned PDFs & Video (~104 MB)");
    private final CheckBox audioCheckBox = new CheckBox("Audio Encoder — Audio & Video Speech (~180 MB)");
    private final ProgressBar downloadBar = new ProgressBar(0);
    private final Label downloadDetailLabel = new Label("");
    private final Button downloadModelsButton = new Button("Download / Verify Models");
    private final Button cancelDownloadButton = new Button("Cancel");

    private final Label ffmpegStatusLabel = new Label("Checking FFmpeg compatibility...");
    private final Button checkFfmpegButton = new Button("Re-test FFmpeg");
    private final Button installFfmpegButton = new Button("Install FFmpeg");

    public SetupDialog(Window owner, Path modelsDir, Runnable onSetupCompleted) {
        this.modelsDir = modelsDir;
        this.onSetupCompleted = onSetupCompleted;

        stage.setTitle("Zati-Khoji — Setup & Compatibility Check");
        stage.initModality(Modality.APPLICATION_MODAL);
        if (owner != null) {
            stage.initOwner(owner);
        }

        textCheckBox.setSelected(true);
        textCheckBox.setDisable(true);
        visionCheckBox.setSelected(true);
        audioCheckBox.setSelected(true);

        downloadBar.setMaxWidth(Double.MAX_VALUE);
        downloadBar.setVisible(false);
        downloadDetailLabel.getStyleClass().add("result-path");

        downloadModelsButton.getStyleClass().add("accent-button");
        downloadModelsButton.setOnAction(e -> startModelDownload());

        cancelDownloadButton.getStyleClass().add("secondary-button");
        cancelDownloadButton.setDisable(true);
        cancelDownloadButton.setOnAction(e -> {
            cancelDownload.set(true);
            downloadDetailLabel.setText("Cancelling download...");
            cancelDownloadButton.setDisable(true);
        });

        checkFfmpegButton.getStyleClass().add("secondary-button");
        checkFfmpegButton.setOnAction(e -> runFfmpegCheckAsync());

        installFfmpegButton.getStyleClass().add("primary-button");
        installFfmpegButton.setVisible(false);
        installFfmpegButton.setManaged(false);
        installFfmpegButton.setOnAction(e -> installFfmpegAsync());

        Button closeButton = new Button("Close");
        closeButton.getStyleClass().add("secondary-button");
        closeButton.setOnAction(e -> stage.close());

        Label header = new Label("Setup & Compatibility Check");
        header.getStyleClass().add("result-title");

        Label modelHeader = new Label("1. EmbeddingGemma 2 Local AI Models (Apache 2.0)");
        modelHeader.getStyleClass().add("section-title");
        modelStatusLabel.setWrapText(true);

        HBox modelActions = new HBox(8, downloadModelsButton, cancelDownloadButton);
        modelActions.setAlignment(Pos.CENTER_LEFT);

        Label ffmpegHeader = new Label("2. FFmpeg Media Decoder (for MP3, M4A, MP4, MKV)");
        ffmpegHeader.getStyleClass().add("section-title");
        ffmpegStatusLabel.setWrapText(true);

        HBox ffmpegActions = new HBox(8, checkFfmpegButton, installFfmpegButton);
        ffmpegActions.setAlignment(Pos.CENTER_LEFT);

        Region footerSpacer = new Region();
        HBox.setHgrow(footerSpacer, Priority.ALWAYS);
        HBox footer = new HBox(8, footerSpacer, closeButton);

        VBox root = new VBox(
                10,
                header,
                new Separator(),
                modelHeader,
                modelStatusLabel,
                textCheckBox,
                visionCheckBox,
                audioCheckBox,
                downloadBar,
                downloadDetailLabel,
                modelActions,
                new Separator(),
                ffmpegHeader,
                ffmpegStatusLabel,
                ffmpegActions,
                new Separator(),
                footer
        );
        root.setPadding(new Insets(18));
        root.setPrefWidth(560);

        Scene scene = new Scene(root);
        URL stylesheet = SetupDialog.class.getResource("/com/zatikhoji/ui/styles.css");
        if (stylesheet != null) {
            scene.getStylesheets().add(stylesheet.toExternalForm());
        }
        stage.setScene(scene);

        stage.setOnHidden(e -> {
            cancelDownload.set(true);
            worker.shutdownNow();
            if (modelsChanged.get() && onSetupCompleted != null) {
                onSetupCompleted.run();
            }
        });
    }

    public void show() {
        refreshModelStatus();
        runFfmpegCheckAsync();
        stage.show();
    }

    private void refreshModelStatus() {
        ModelRegistry.ValidationResult validation = ModelRegistry.validateLocalModels(modelsDir);
        modelStatusLabel.setText(validation.message() + "\nFolder: " + modelsDir);
        applyStatusStyle(modelStatusLabel, switch (validation.status()) {
            case VERIFIED -> "status-ok";
            case UNVERIFIED_VERSION, INCOMPLETE -> "status-warn";
            case MISSING -> "status-error";
        });
        visionCheckBox.setSelected(true);
        audioCheckBox.setSelected(true);
    }

    private void startModelDownload() {
        List<ModelRegistry.ModelArtifact> toDownload = new ArrayList<>(ModelRegistry.TEXT_ARTIFACTS);
        if (visionCheckBox.isSelected()) {
            toDownload.addAll(ModelRegistry.VISION_ARTIFACTS);
        }
        if (audioCheckBox.isSelected()) {
            toDownload.addAll(ModelRegistry.AUDIO_ARTIFACTS);
        }

        cancelDownload.set(false);
        downloadModelsButton.setDisable(true);
        cancelDownloadButton.setDisable(false);
        downloadBar.setVisible(true);
        downloadBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
        downloadDetailLabel.setText("Connecting to Hugging Face (" + ModelRegistry.REPO_ID + ")...");

        worker.submit(() -> {
            ModelDownloadService downloader = new ModelDownloadService();
            try {
                downloader.downloadArtifacts(
                        toDownload,
                        modelsDir,
                        cancelDownload::get,
                        progress -> {
                            String detail;
                            double frac = progress.fraction();
                            if (progress.totalBytes() > 0) {
                                double dlMb = progress.bytesDownloaded() / (1024.0 * 1024.0);
                                double totalMb = progress.totalBytes() / (1024.0 * 1024.0);
                                detail = String.format(Locale.ROOT, "[%d/%d] %s — %.1f / %.1f MB (%d%%)",
                                        progress.fileIndex(), progress.totalFiles(), progress.fileName(),
                                        dlMb, totalMb, (int) Math.round(frac * 100.0));
                            } else {
                                detail = String.format(Locale.ROOT, "[%d/%d] Downloading %s...",
                                        progress.fileIndex(), progress.totalFiles(), progress.fileName());
                            }
                            Platform.runLater(() -> {
                                downloadDetailLabel.setText(detail);
                                downloadBar.setProgress(frac >= 0 ? frac : ProgressBar.INDETERMINATE_PROGRESS);
                            });
                        }
                );
                modelsChanged.set(true);
                Platform.runLater(() -> {
                    downloadBar.setProgress(1.0);
                    downloadDetailLabel.setText("All selected models downloaded and verified.");
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                Platform.runLater(() -> {
                    downloadDetailLabel.setText("Download cancelled.");
                    downloadBar.setVisible(false);
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            } catch (Exception e) {
                Platform.runLater(() -> {
                    downloadDetailLabel.setText("Warning: " + e.getMessage());
                    downloadBar.setVisible(false);
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            }
        });
    }

    private void runFfmpegCheckAsync() {
        ffmpegStatusLabel.setText("Running FFmpeg audio & video compatibility tests...");
        checkFfmpegButton.setDisable(true);
        installFfmpegButton.setDisable(true);

        worker.submit(() -> {
            FfmpegDiagnostics.CheckResult result = FfmpegDiagnostics.check();
            Platform.runLater(() -> {
                checkFfmpegButton.setDisable(false);
                installFfmpegButton.setDisable(false);
                ffmpegStatusLabel.setText(result.message());
                applyStatusStyle(ffmpegStatusLabel, switch (result.status()) {
                    case COMPATIBLE -> "status-ok";
                    case INCOMPATIBLE -> "status-warn";
                    case MISSING -> "status-error";
                });
                boolean showInstall = result.status() == FfmpegDiagnostics.Status.MISSING;
                installFfmpegButton.setVisible(showInstall);
                installFfmpegButton.setManaged(showInstall);
            });
        });
    }

    private void installFfmpegAsync() {
        installFfmpegButton.setDisable(true);
        checkFfmpegButton.setDisable(true);
        ffmpegStatusLabel.setText("Installing FFmpeg (" + FfmpegDiagnostics.manualInstallInstructions() + ")...");

        worker.submit(() -> {
            try {
                int exitCode = FfmpegDiagnostics.installViaPackageManager();
                if (exitCode == 0) {
                    Platform.runLater(() -> {
                        ffmpegStatusLabel.setText("FFmpeg installed! Re-running compatibility test...");
                        runFfmpegCheckAsync();
                    });
                } else {
                    Platform.runLater(() -> {
                        ffmpegStatusLabel.setText("Automatic install did not complete (code " + exitCode
                                + "). Please run manually: " + FfmpegDiagnostics.manualInstallInstructions());
                        applyStatusStyle(ffmpegStatusLabel, "status-warn");
                        installFfmpegButton.setDisable(false);
                        checkFfmpegButton.setDisable(false);
                    });
                }
            } catch (Exception e) {
                Platform.runLater(() -> {
                    ffmpegStatusLabel.setText("Could not launch installer: " + e.getMessage()
                            + "\nInstall manually: " + FfmpegDiagnostics.manualInstallInstructions());
                    applyStatusStyle(ffmpegStatusLabel, "status-warn");
                    installFfmpegButton.setDisable(false);
                    checkFfmpegButton.setDisable(false);
                });
            }
        });
    }

    private static void applyStatusStyle(Label label, String styleClass) {
        label.getStyleClass().removeAll("status-ok", "status-warn", "status-error");
        label.getStyleClass().add(styleClass);
    }
}
