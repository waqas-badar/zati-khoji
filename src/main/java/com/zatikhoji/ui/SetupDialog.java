package com.zatikhoji.ui;

import com.zatikhoji.core.config.AppStateStore;
import com.zatikhoji.core.config.AppVersion;
import com.zatikhoji.core.setup.FfmpegDiagnostics;
import com.zatikhoji.core.setup.ModelDownloadService;
import com.zatikhoji.core.setup.ModelRegistry;
import com.zatikhoji.core.setup.UpdateCheckService;
import com.zatikhoji.util.DesktopFileHelper;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Separator;
import javafx.scene.input.Clipboard;
import javafx.scene.input.ClipboardContent;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.Modality;
import javafx.stage.Stage;
import javafx.stage.Window;

import java.io.IOException;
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
 * ONNX models (with 4-chunk parallel resume), verifying/installing FFmpeg, and checking for updates.
 */
public class SetupDialog {

    private static final int CHUNK_BAR_COUNT = ModelDownloadService.DEFAULT_CHUNK_COUNT;

    private final Stage stage = new Stage();
    private final AppStateStore stateStore;
    private final Path modelsDir;
    private final Runnable onSetupCompleted;
    private final ExecutorService worker = Executors.newCachedThreadPool(r -> {
        Thread t = new Thread(r, "zati-khoji-setup-worker");
        t.setDaemon(true);
        return t;
    });
    private final AtomicBoolean cancelDownload = new AtomicBoolean(false);
    private final AtomicBoolean modelsChanged = new AtomicBoolean(false);

    // Section 1: Models
    private final Label modelStatusLabel = new Label("Checking local AI models...");
    private final CheckBox textCheckBox = new CheckBox("Text + Code Encoder (Required, ~198 MB)");
    private final CheckBox visionCheckBox = new CheckBox("Vision Encoder \u2014 Images, Scanned PDFs & Video (~104 MB)");
    private final CheckBox audioCheckBox = new CheckBox("Audio Encoder \u2014 Audio & Video Speech (~180 MB)");
    private final ProgressBar downloadBar = new ProgressBar(0);
    private final HBox chunkProgressStrip = new HBox(8);
    private final ProgressBar[] chunkBars = new ProgressBar[CHUNK_BAR_COUNT];
    private final Label[] chunkLabels = new Label[CHUNK_BAR_COUNT];
    private final Label downloadDetailLabel = new Label("");
    private final Button downloadModelsButton = new Button("Download / Verify Models");
    private final Button cancelDownloadButton = new Button("Pause / Cancel");
    private final Button copyModelErrorButton = new Button("Copy Error");
    private String lastModelError = "";

    // Section 2: FFmpeg
    private final Label ffmpegStatusLabel = new Label("Checking FFmpeg compatibility...");
    private final Button checkFfmpegButton = new Button("Re-test FFmpeg");
    private final Button installFfmpegButton = new Button("Install FFmpeg");
    private final Button copyFfmpegErrorButton = new Button("Copy Error");
    private String lastFfmpegError = "";

    // Section 3: Updates
    private final Label updateStatusLabel = new Label(
            "Current version: v" + AppVersion.CURRENT + ". Click 'Check for Updates' to check GitHub Releases.");
    private final CheckBox autoCheckUpdatesBox = new CheckBox(
            "Check for updates on startup (optional \u2014 connects to GitHub)");
    private final Button checkUpdatesButton = new Button("Check for Updates");
    private final Button downloadUpdateButton = new Button("Download Update");
    private final Button copyUpdateErrorButton = new Button("Copy Error");
    private String lastUpdateError = "";
    private String latestReleaseUrl = AppVersion.RELEASES_PAGE_URL;

    public SetupDialog(Window owner, Path modelsDir, Runnable onSetupCompleted) {
        this(owner, null, modelsDir, onSetupCompleted);
    }

    public SetupDialog(Window owner, AppStateStore stateStore, Runnable onSetupCompleted) {
        this(owner, stateStore, stateStore.getModelsDir(), onSetupCompleted);
    }

    private SetupDialog(Window owner, AppStateStore stateStore, Path modelsDir, Runnable onSetupCompleted) {
        this.stateStore = stateStore;
        this.modelsDir = modelsDir;
        this.onSetupCompleted = onSetupCompleted;

        stage.setTitle("Zati-Khoji \u2014 Setup & Compatibility Check");
        stage.initModality(Modality.APPLICATION_MODAL);
        if (owner != null) {
            stage.initOwner(owner);
        }

        // Section 1 setup
        textCheckBox.setSelected(true);
        textCheckBox.setDisable(true);
        visionCheckBox.setSelected(true);
        audioCheckBox.setSelected(true);

        downloadBar.setMaxWidth(Double.MAX_VALUE);
        downloadBar.setVisible(false);
        downloadBar.setManaged(false);

        for (int i = 0; i < CHUNK_BAR_COUNT; i++) {
            Label lbl = new Label("Chunk " + (i + 1) + ": 0%");
            lbl.getStyleClass().add("chunk-label");
            ProgressBar bar = new ProgressBar(0);
            bar.setMaxWidth(Double.MAX_VALUE);
            bar.setPrefHeight(8);
            bar.setMaxHeight(8);
            bar.getStyleClass().add("chunk-progress-bar");
            chunkLabels[i] = lbl;
            chunkBars[i] = bar;

            VBox chunkCol = new VBox(3, lbl, bar);
            HBox.setHgrow(chunkCol, Priority.ALWAYS);
            chunkProgressStrip.getChildren().add(chunkCol);
        }
        setChunkStripVisible(false);

        downloadDetailLabel.getStyleClass().add("result-path");
        downloadDetailLabel.setWrapText(true);
        downloadDetailLabel.setMinHeight(Region.USE_PREF_SIZE);

        downloadModelsButton.getStyleClass().add("accent-button");
        downloadModelsButton.setOnAction(e -> startModelDownload());

        cancelDownloadButton.getStyleClass().add("secondary-button");
        cancelDownloadButton.setDisable(true);
        cancelDownloadButton.setOnAction(e -> {
            cancelDownload.set(true);
            downloadDetailLabel.setText("Pausing download... partial progress will be saved for resume.");
            cancelDownloadButton.setDisable(true);
        });

        copyModelErrorButton.getStyleClass().add("link-button");
        setCopyButtonVisible(copyModelErrorButton, false);
        copyModelErrorButton.setOnAction(e -> copyToClipboard(lastModelError, copyModelErrorButton));

        // Section 2 setup
        checkFfmpegButton.getStyleClass().add("secondary-button");
        checkFfmpegButton.setOnAction(e -> runFfmpegCheckAsync());

        installFfmpegButton.getStyleClass().add("primary-button");
        installFfmpegButton.setVisible(false);
        installFfmpegButton.setManaged(false);
        installFfmpegButton.setOnAction(e -> installFfmpegAsync());

        copyFfmpegErrorButton.getStyleClass().add("link-button");
        setCopyButtonVisible(copyFfmpegErrorButton, false);
        copyFfmpegErrorButton.setOnAction(e -> copyToClipboard(lastFfmpegError, copyFfmpegErrorButton));

        // Section 3 setup (Updates)
        updateStatusLabel.setWrapText(true);
        updateStatusLabel.setMinHeight(Region.USE_PREF_SIZE);
        updateStatusLabel.getStyleClass().add("result-path");

        if (stateStore != null) {
            autoCheckUpdatesBox.setSelected(stateStore.isCheckUpdatesOnStartup());
            autoCheckUpdatesBox.setOnAction(e -> {
                try {
                    stateStore.setCheckUpdatesOnStartup(autoCheckUpdatesBox.isSelected());
                } catch (IOException ex) {
                    updateStatusLabel.setText("Could not save preference: " + ex.getMessage());
                }
            });
        } else {
            autoCheckUpdatesBox.setVisible(false);
            autoCheckUpdatesBox.setManaged(false);
        }

        checkUpdatesButton.getStyleClass().add("secondary-button");
        checkUpdatesButton.setOnAction(e -> runUpdateCheckAsync());

        downloadUpdateButton.getStyleClass().add("accent-button");
        downloadUpdateButton.setVisible(false);
        downloadUpdateButton.setManaged(false);
        downloadUpdateButton.setOnAction(e -> openLatestReleasePage());

        copyUpdateErrorButton.getStyleClass().add("link-button");
        setCopyButtonVisible(copyUpdateErrorButton, false);
        copyUpdateErrorButton.setOnAction(e -> copyToClipboard(lastUpdateError, copyUpdateErrorButton));

        Button closeButton = new Button("Close");
        closeButton.getStyleClass().add("secondary-button");
        closeButton.setOnAction(e -> stage.close());

        Label header = new Label("Setup & Compatibility Check");
        header.getStyleClass().add("result-title");

        Label modelHeader = new Label("1. EmbeddingGemma 2 Local AI Models (Apache 2.0)");
        modelHeader.getStyleClass().add("section-title");
        modelStatusLabel.setWrapText(true);
        modelStatusLabel.setMinHeight(Region.USE_PREF_SIZE);

        HBox modelActions = new HBox(8, downloadModelsButton, cancelDownloadButton, copyModelErrorButton);
        modelActions.setAlignment(Pos.CENTER_LEFT);

        Label ffmpegHeader = new Label("2. FFmpeg Media Decoder (for MP3, M4A, MP4, MKV)");
        ffmpegHeader.getStyleClass().add("section-title");
        ffmpegStatusLabel.setWrapText(true);
        ffmpegStatusLabel.setMinHeight(Region.USE_PREF_SIZE);

        HBox ffmpegActions = new HBox(8, checkFfmpegButton, installFfmpegButton, copyFfmpegErrorButton);
        ffmpegActions.setAlignment(Pos.CENTER_LEFT);

        Label updatesHeader = new Label("3. Application Updates (Zati-Khoji v" + AppVersion.CURRENT + ")");
        updatesHeader.getStyleClass().add("section-title");

        HBox updateActions = new HBox(8, checkUpdatesButton, downloadUpdateButton, copyUpdateErrorButton);
        updateActions.setAlignment(Pos.CENTER_LEFT);

        Region footerSpacer = new Region();
        HBox.setHgrow(footerSpacer, Priority.ALWAYS);
        HBox footer = new HBox(8, footerSpacer, closeButton);

        VBox content = new VBox(
                10,
                header,
                new Separator(),
                modelHeader,
                modelStatusLabel,
                textCheckBox,
                visionCheckBox,
                audioCheckBox,
                downloadBar,
                chunkProgressStrip,
                downloadDetailLabel,
                modelActions,
                new Separator(),
                ffmpegHeader,
                ffmpegStatusLabel,
                ffmpegActions,
                new Separator(),
                updatesHeader,
                updateStatusLabel,
                autoCheckUpdatesBox,
                updateActions,
                new Separator(),
                footer
        );
        content.setPadding(new Insets(18));
        content.setPrefWidth(580);

        ScrollPane scrollPane = new ScrollPane(content);
        scrollPane.setFitToWidth(true);
        scrollPane.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        scrollPane.setStyle("-fx-background-color: transparent; -fx-background: #f7f5f0;");

        Scene scene = new Scene(scrollPane, 600, 620);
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
        lastModelError = "";
        setCopyButtonVisible(copyModelErrorButton, false);
        downloadModelsButton.setDisable(true);
        cancelDownloadButton.setDisable(false);
        downloadBar.setVisible(true);
        downloadBar.setManaged(true);
        downloadBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
        setChunkStripVisible(false);
        downloadDetailLabel.setText("Connecting to Hugging Face (" + ModelRegistry.REPO_ID + ")...");

        worker.submit(() -> {
            ModelDownloadService downloader = new ModelDownloadService();
            try {
                downloader.downloadArtifacts(
                        toDownload,
                        modelsDir,
                        cancelDownload::get,
                        progress -> {
                            String detail = formatDownloadDetail(progress);
                            double frac = progress.fraction();
                            Platform.runLater(() -> {
                                downloadDetailLabel.setText(detail);
                                downloadBar.setProgress(frac >= 0 ? frac : ProgressBar.INDETERMINATE_PROGRESS);
                                updateChunkBars(progress);
                            });
                        }
                );
                modelsChanged.set(true);
                Platform.runLater(() -> {
                    downloadBar.setProgress(1.0);
                    setChunkStripVisible(false);
                    downloadDetailLabel.setText("All selected models downloaded and verified.");
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                Platform.runLater(() -> {
                    downloadDetailLabel.setText(
                            "Download paused. Click 'Download / Verify Models' anytime to resume where you left off.");
                    downloadBar.setVisible(false);
                    downloadBar.setManaged(false);
                    setChunkStripVisible(false);
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            } catch (Exception e) {
                String errorText = "Model download error: " + e.getMessage() + "\nModels folder: " + modelsDir;
                Platform.runLater(() -> {
                    lastModelError = errorText;
                    downloadDetailLabel.setText(
                            "Warning: " + e.getMessage() + " (Partial progress saved \u2014 click Download to resume.)");
                    setCopyButtonVisible(copyModelErrorButton, true);
                    downloadBar.setVisible(false);
                    downloadBar.setManaged(false);
                    setChunkStripVisible(false);
                    downloadModelsButton.setDisable(false);
                    cancelDownloadButton.setDisable(true);
                    refreshModelStatus();
                });
            }
        });
    }

    private static String formatDownloadDetail(ModelDownloadService.DownloadProgress progress) {
        double frac = progress.fraction();
        String speedSuffix = progress.bytesPerSecond() > 1024
                ? String.format(Locale.ROOT, " \u2022 %.1f MB/s", progress.bytesPerSecond() / (1024.0 * 1024.0))
                : "";
        if (progress.totalBytes() > 0) {
            double dlMb = progress.bytesDownloaded() / (1024.0 * 1024.0);
            double totalMb = progress.totalBytes() / (1024.0 * 1024.0);
            String modeTag = progress.isMultiChunk() ? " (" + progress.chunkTotals().length + " chunks)" : "";
            return String.format(Locale.ROOT, "[%d/%d] %s \u2014 %.1f / %.1f MB (%d%%)%s%s",
                    progress.fileIndex(), progress.totalFiles(), progress.fileName(),
                    dlMb, totalMb, (int) Math.round(frac * 100.0), modeTag, speedSuffix);
        }
        return String.format(Locale.ROOT, "[%d/%d] Downloading %s...%s",
                progress.fileIndex(), progress.totalFiles(), progress.fileName(), speedSuffix);
    }

    private void updateChunkBars(ModelDownloadService.DownloadProgress progress) {
        if (!progress.isMultiChunk()) {
            setChunkStripVisible(false);
            return;
        }
        setChunkStripVisible(true);
        int count = Math.min(CHUNK_BAR_COUNT, progress.chunkTotals().length);
        for (int i = 0; i < count; i++) {
            double chunkFrac = progress.chunkFraction(i);
            chunkBars[i].setProgress(chunkFrac);
            chunkLabels[i].setText("Chunk " + (i + 1) + ": " + (int) Math.round(chunkFrac * 100.0) + "%");
        }
    }

    private void setChunkStripVisible(boolean visible) {
        chunkProgressStrip.setVisible(visible);
        chunkProgressStrip.setManaged(visible);
    }

    private void runFfmpegCheckAsync() {
        ffmpegStatusLabel.setText("Running FFmpeg audio & video compatibility tests...");
        lastFfmpegError = "";
        setCopyButtonVisible(copyFfmpegErrorButton, false);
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
                if (result.status() == FfmpegDiagnostics.Status.INCOMPATIBLE) {
                    lastFfmpegError = result.message() + "\nExecutable: " + result.executablePath();
                    setCopyButtonVisible(copyFfmpegErrorButton, true);
                }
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
                    String errMsg = "Automatic install did not complete (code " + exitCode
                            + "). Please run manually: " + FfmpegDiagnostics.manualInstallInstructions();
                    Platform.runLater(() -> {
                        lastFfmpegError = errMsg;
                        ffmpegStatusLabel.setText(errMsg);
                        applyStatusStyle(ffmpegStatusLabel, "status-warn");
                        setCopyButtonVisible(copyFfmpegErrorButton, true);
                        installFfmpegButton.setDisable(false);
                        checkFfmpegButton.setDisable(false);
                    });
                }
            } catch (Exception e) {
                String errMsg = "Could not launch installer: " + e.getMessage()
                        + "\nInstall manually: " + FfmpegDiagnostics.manualInstallInstructions();
                Platform.runLater(() -> {
                    lastFfmpegError = errMsg;
                    ffmpegStatusLabel.setText(errMsg);
                    applyStatusStyle(ffmpegStatusLabel, "status-warn");
                    setCopyButtonVisible(copyFfmpegErrorButton, true);
                    installFfmpegButton.setDisable(false);
                    checkFfmpegButton.setDisable(false);
                });
            }
        });
    }

    private void runUpdateCheckAsync() {
        checkUpdatesButton.setDisable(true);
        downloadUpdateButton.setVisible(false);
        downloadUpdateButton.setManaged(false);
        lastUpdateError = "";
        setCopyButtonVisible(copyUpdateErrorButton, false);
        updateStatusLabel.setText("Checking GitHub Releases for updates...");
        updateStatusLabel.getStyleClass().removeAll("status-ok", "status-warn", "status-error");

        worker.submit(() -> {
            UpdateCheckService service = new UpdateCheckService();
            UpdateCheckService.UpdateCheckResult result = service.checkForUpdates();
            Platform.runLater(() -> {
                checkUpdatesButton.setDisable(false);
                latestReleaseUrl = result.releaseUrl();
                switch (result.status()) {
                    case UP_TO_DATE -> {
                        updateStatusLabel.setText(result.message());
                        applyStatusStyle(updateStatusLabel, "status-ok");
                    }
                    case UPDATE_AVAILABLE -> {
                        String text = result.message();
                        if (result.releaseNotes() != null && !result.releaseNotes().isBlank()) {
                            text += "\n" + result.releaseNotes();
                        }
                        updateStatusLabel.setText(text);
                        applyStatusStyle(updateStatusLabel, "status-warn");
                        downloadUpdateButton.setText("Download v" + result.latestVersion());
                        downloadUpdateButton.setVisible(true);
                        downloadUpdateButton.setManaged(true);
                    }
                    case ERROR -> {
                        lastUpdateError = result.message();
                        updateStatusLabel.setText(result.message());
                        applyStatusStyle(updateStatusLabel, "status-error");
                        setCopyButtonVisible(copyUpdateErrorButton, true);
                    }
                }
            });
        });
    }

    private void openLatestReleasePage() {
        try {
            DesktopFileHelper.openUrl(latestReleaseUrl);
        } catch (IOException e) {
            lastUpdateError = "Could not open browser for " + latestReleaseUrl + ": " + e.getMessage();
            updateStatusLabel.setText(lastUpdateError);
            applyStatusStyle(updateStatusLabel, "status-warn");
            setCopyButtonVisible(copyUpdateErrorButton, true);
        }
    }

    private static void setCopyButtonVisible(Button button, boolean visible) {
        button.setText("Copy Error");
        button.setVisible(visible);
        button.setManaged(visible);
    }

    private static void copyToClipboard(String text, Button button) {
        if (text == null || text.isBlank()) {
            return;
        }
        ClipboardContent content = new ClipboardContent();
        content.putString(text);
        Clipboard.getSystemClipboard().setContent(content);
        button.setText("Copied!");
    }

    private static void applyStatusStyle(Label label, String styleClass) {
        label.getStyleClass().removeAll("status-ok", "status-warn", "status-error");
        label.getStyleClass().add(styleClass);
    }
}
