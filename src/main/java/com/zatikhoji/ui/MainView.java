package com.zatikhoji.ui;

import com.zatikhoji.core.config.AppStateStore;
import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.embedding.EmbeddingGemma2Service;
import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.search.DateFilter;
import com.zatikhoji.core.search.GroupedSearchResult;
import com.zatikhoji.core.search.IndexingProgress;
import com.zatikhoji.core.search.IndexingService;
import com.zatikhoji.core.search.LuceneIndexService;
import com.zatikhoji.core.search.SearchFilter;
import com.zatikhoji.core.search.SearchMode;
import com.zatikhoji.core.search.SearchResult;
import com.zatikhoji.core.setup.FfmpegDiagnostics;
import com.zatikhoji.core.setup.ModelRegistry;
import com.zatikhoji.core.setup.UpdateCheckService;
import com.zatikhoji.util.DesktopFileHelper;
import javafx.application.Platform;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.control.Alert;
import javafx.scene.control.Button;
import javafx.scene.control.ChoiceDialog;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.ListCell;
import javafx.scene.control.ListView;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.TextField;
import javafx.scene.control.Tooltip;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.DirectoryChooser;
import javafx.stage.Window;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Main JavaFX view wiring together watched folders/drives, background indexing,
 * and hybrid/semantic/keyword search.
 */
public class MainView extends BorderPane {

    private static final Logger LOGGER = LoggerFactory.getLogger(MainView.class);

    private final AppStateStore stateStore;
    private final IngestionConfig ingestionConfig;

    private final ExecutorService indexExecutor;
    private final ExecutorService searchExecutor;

    private final AtomicBoolean engineReady = new AtomicBoolean(false);
    private final AtomicBoolean indexingActive = new AtomicBoolean(false);
    private final AtomicBoolean cancelRequested = new AtomicBoolean(false);

    private volatile EmbeddingService embeddingService;
    private volatile LuceneIndexService luceneIndexService;
    private volatile IndexingService indexingService;

    private final ObservableList<Path> watchedRoots = FXCollections.observableArrayList();
    private final Map<Path, FolderProgressState> folderProgressByRoot = new HashMap<>();
    private final ObservableList<GroupedSearchResult> searchResults = FXCollections.observableArrayList();
    private final Set<Path> expandedResultFiles = new HashSet<>();

    private final TextField searchField = new TextField();
    private final Button searchButton = new Button("Search");
    private final ComboBox<SearchMode> modeComboBox = new ComboBox<>();
    private final ComboBox<DateFilter> dateFilterComboBox = new ComboBox<>();
    private final ComboBox<Integer> topKComboBox = new ComboBox<>();

    private final ListView<Path> rootsListView = new ListView<>(watchedRoots);
    private final Button addFolderButton = new Button("Add Folder");
    private final Button addDriveButton = new Button("Add Drive");
    private final Button removeRootButton = new Button("Remove");
    private final Button indexAllButton = new Button("Index All");
    private final Button cancelIndexButton = new Button("Cancel");

    private final ListView<GroupedSearchResult> resultsListView = new ListView<>(searchResults);
    private final Label emptyStateTitle = new Label("Loading offline embedding model...");
    private final Label emptyStateSubtitle = new Label("Preparing local ONNX runtime and search index.");

    private final Label statusLabel = new Label("Loading offline embedding model...");
    private final Label modelBadgeLabel = new Label("embeddinggemma-2 \u2022 Offline");
    private final Button updateBadgeButton = new Button("Update Available");
    private final Button setupButton = new Button("Setup");
    private final ProgressBar progressBar = new ProgressBar(ProgressBar.INDETERMINATE_PROGRESS);

    public MainView(AppStateStore stateStore) {
        this(stateStore, IngestionConfig.defaults());
    }

    public MainView(AppStateStore stateStore, IngestionConfig ingestionConfig) {
        this.stateStore = Objects.requireNonNull(stateStore, "stateStore must not be null");
        this.ingestionConfig = Objects.requireNonNull(ingestionConfig, "ingestionConfig must not be null");

        this.indexExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "zati-khoji-index-worker");
            t.setDaemon(true);
            return t;
        });
        this.searchExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "zati-khoji-search-worker");
            t.setDaemon(true);
            return t;
        });

        setTop(buildTopBar());
        setLeft(buildSidebar());
        setCenter(buildCenterResults());
        setBottom(buildStatusBar());

        updateControlsEnabledState();
    }

    /**
     * Initializes the offline ONNX embedding model, Lucene index, and watched roots
     * off the JavaFX Application Thread.
     */
    public void initializeAsync() {
        indexExecutor.submit(() -> {
            try {
                List<Path> savedRoots = stateStore.loadWatchedRoots();
                Path modelsDir = stateStore.getModelsDir();
                ModelRegistry.ValidationResult validation = ModelRegistry.validateLocalModels(modelsDir);

                if (!validation.textReady()) {
                    Platform.runLater(() -> {
                        watchedRoots.setAll(savedRoots);
                        setIdleStatus("Setup required: EmbeddingGemma 2 models missing");
                        emptyStateTitle.setText("EmbeddingGemma 2 model files not found");
                        emptyStateSubtitle.setText(
                                "Click Setup in the bottom-right corner to download the verified EmbeddingGemma 2 ONNX models.");
                        updateControlsEnabledState();
                        openSetupDialog();
                    });
                    return;
                }

                FfmpegDiagnostics.CheckResult ffmpegCheck = FfmpegDiagnostics.check();

                EmbeddingService embedder = new EmbeddingGemma2Service(
                        modelsDir,
                        msg -> Platform.runLater(() -> statusLabel.setText(msg))
                );
                LuceneIndexService lucene = new LuceneIndexService(stateStore.getIndexDir(embedder.modelId()));
                IndexingService indexer = new IndexingService(lucene, embedder);

                this.embeddingService = embedder;
                this.luceneIndexService = lucene;
                this.indexingService = indexer;
                this.engineReady.set(true);

                String startupStatus = buildStartupStatus(validation, ffmpegCheck);

                Platform.runLater(() -> {
                    watchedRoots.setAll(savedRoots);
                    List<String> modalities = new java.util.ArrayList<>();
                    modalities.add("Text");
                    if (embedder.supportsVision()) {
                        modalities.add("Vision");
                    }
                    if (embedder.supportsAudio()) {
                        modalities.add("Audio");
                    }
                    modelBadgeLabel.setText("embeddinggemma-2 (" + String.join(" + ", modalities) + ") \u2022 Offline");
                    setIdleStatus(startupStatus);
                    refreshEmptyState(null);
                    updateControlsEnabledState();
                });

                if (stateStore.isCheckUpdatesOnStartup()) {
                    checkForUpdatesSilentlyAsync();
                }
            } catch (Exception e) {
                LOGGER.error("Failed to initialize Zati Khoji engine", e);
                Platform.runLater(() -> {
                    setIdleStatus("Initialization failed: " + e.getMessage());
                    emptyStateTitle.setText("Failed to initialize local search engine");
                    emptyStateSubtitle.setText(e.getMessage());
                    showError("Initialization Error", "Could not initialize local search engine:\n" + e.getMessage());
                });
            }
        });
    }

    /**
     * Cancels active indexing, shuts down background threads, and closes Lucene cleanly.
     */
    public void shutdown() {
        cancelRequested.set(true);
        searchExecutor.shutdownNow();
        indexExecutor.shutdownNow();
        try {
            indexExecutor.awaitTermination(3, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        EmbeddingService embedder = this.embeddingService;
        if (embedder != null) {
            try {
                embedder.close();
            } catch (Exception e) {
                LOGGER.warn("Error closing EmbeddingService: {}", e.getMessage());
            }
        }
        LuceneIndexService lucene = this.luceneIndexService;
        if (lucene != null) {
            try {
                lucene.close();
            } catch (IOException e) {
                LOGGER.warn("Error closing LuceneIndexService: {}", e.getMessage());
            }
        }
    }

    private HBox buildTopBar() {
        HBox brandBox = new HBox(8);
        brandBox.setAlignment(Pos.CENTER_LEFT);
        try (var iconStream = MainView.class.getResourceAsStream("/com/zatikhoji/ui/app-icon.png")) {
            if (iconStream != null) {
                ImageView iconView = new ImageView(new Image(iconStream, 32, 32, true, true));
                iconView.setFitWidth(30);
                iconView.setFitHeight(30);
                iconView.setSmooth(true);
                brandBox.getChildren().add(iconView);
            }
        } catch (Exception ignored) {
        }
        Label brandLabel = new Label("Zati Khoji");
        brandLabel.getStyleClass().add("app-brand");
        brandBox.getChildren().add(brandLabel);

        searchField.setPromptText("Search your local files...");
        searchField.getStyleClass().add("search-field");
        searchField.setOnAction(e -> triggerSearch());
        HBox.setHgrow(searchField, Priority.ALWAYS);

        modeComboBox.setItems(FXCollections.observableArrayList(SearchMode.values()));
        modeComboBox.setValue(SearchMode.SEMANTIC);
        modeComboBox.getStyleClass().add("topbar-combo");
        modeComboBox.setTooltip(new Tooltip("Search mode"));
        modeComboBox.setOnAction(e -> {
            if (searchField.getText() != null && !searchField.getText().isBlank()) {
                triggerSearch();
            }
        });

        dateFilterComboBox.setItems(FXCollections.observableArrayList(DateFilter.values()));
        dateFilterComboBox.setValue(DateFilter.ANY_TIME);
        dateFilterComboBox.getStyleClass().add("topbar-combo");
        dateFilterComboBox.setTooltip(new Tooltip("Filter by modified date"));
        dateFilterComboBox.setOnAction(e -> {
            if (searchField.getText() != null && !searchField.getText().isBlank()) {
                triggerSearch();
            }
        });

        topKComboBox.setItems(FXCollections.observableArrayList(10, 20, 50));
        topKComboBox.setValue(20);
        topKComboBox.getStyleClass().add("topbar-combo");
        topKComboBox.setTooltip(new Tooltip("Max files"));

        searchButton.getStyleClass().add("accent-button");
        searchButton.setOnAction(e -> triggerSearch());

        HBox topBar = new HBox(10, brandBox, searchField, modeComboBox, dateFilterComboBox, topKComboBox, searchButton);
        topBar.setAlignment(Pos.CENTER_LEFT);
        topBar.getStyleClass().add("top-bar");
        return topBar;
    }

    private VBox buildSidebar() {
        Label title = new Label("Folders & Drives");
        title.getStyleClass().add("section-title");

        rootsListView.getStyleClass().add("roots-list");
        rootsListView.setPlaceholder(new Label("No locations added"));
        rootsListView.setCellFactory(lv -> new WatchedRootCell());
        rootsListView.getSelectionModel().selectedItemProperty().addListener(
                (obs, oldVal, newVal) -> updateControlsEnabledState());
        VBox.setVgrow(rootsListView, Priority.ALWAYS);

        addFolderButton.getStyleClass().add("secondary-button");
        addFolderButton.setMaxWidth(Double.MAX_VALUE);
        addFolderButton.setOnAction(e -> handleAddFolder());

        addDriveButton.getStyleClass().add("secondary-button");
        addDriveButton.setMaxWidth(Double.MAX_VALUE);
        addDriveButton.setOnAction(e -> handleAddDrive());

        HBox addRow = new HBox(8, addFolderButton, addDriveButton);
        HBox.setHgrow(addFolderButton, Priority.ALWAYS);
        HBox.setHgrow(addDriveButton, Priority.ALWAYS);

        removeRootButton.getStyleClass().add("danger-button");
        removeRootButton.setMaxWidth(Double.MAX_VALUE);
        removeRootButton.setOnAction(e -> handleRemoveSelectedRoot());

        indexAllButton.getStyleClass().add("primary-button");
        indexAllButton.setMaxWidth(Double.MAX_VALUE);
        indexAllButton.setOnAction(e -> handleIndexAll());

        cancelIndexButton.getStyleClass().add("secondary-button");
        cancelIndexButton.setMaxWidth(Double.MAX_VALUE);
        cancelIndexButton.setOnAction(e -> handleCancelIndexing());

        HBox indexRow = new HBox(8, indexAllButton, cancelIndexButton);
        HBox.setHgrow(indexAllButton, Priority.ALWAYS);
        HBox.setHgrow(cancelIndexButton, Priority.ALWAYS);

        VBox sidebar = new VBox(10, title, rootsListView, addRow, removeRootButton, indexRow);
        sidebar.setPrefWidth(270);
        sidebar.setMinWidth(230);
        sidebar.getStyleClass().add("sidebar");
        return sidebar;
    }

    private ListView<GroupedSearchResult> buildCenterResults() {
        emptyStateTitle.getStyleClass().add("empty-state-title");
        emptyStateSubtitle.getStyleClass().add("empty-state-subtitle");
        emptyStateSubtitle.setWrapText(true);

        VBox placeholder = new VBox(6, emptyStateTitle, emptyStateSubtitle);
        placeholder.setAlignment(Pos.CENTER);
        placeholder.setPadding(new Insets(32));

        resultsListView.setPlaceholder(placeholder);
        resultsListView.getStyleClass().add("results-list");
        resultsListView.setCellFactory(lv -> new GroupedSearchResultCell());
        return resultsListView;
    }

    private HBox buildStatusBar() {
        statusLabel.getStyleClass().add("status-text");

        progressBar.setPrefWidth(150);
        progressBar.setMaxHeight(12);

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);

        modelBadgeLabel.getStyleClass().add("model-badge");

        updateBadgeButton.getStyleClass().add("update-available-button");
        updateBadgeButton.setVisible(false);
        updateBadgeButton.setManaged(false);
        updateBadgeButton.setTooltip(new Tooltip("A newer version of Zati-Khoji is available on GitHub"));

        setupButton.getStyleClass().add("status-action-button");
        setupButton.setTooltip(new Tooltip("Download AI models, verify FFmpeg & check for updates"));
        setupButton.setOnAction(e -> openSetupDialog());

        HBox statusBar = new HBox(10, statusLabel, progressBar, spacer, updateBadgeButton, modelBadgeLabel, setupButton);
        statusBar.setAlignment(Pos.CENTER_LEFT);
        statusBar.getStyleClass().add("status-bar");
        return statusBar;
    }

    private void openSetupDialog() {
        Window owner = getScene() != null ? getScene().getWindow() : null;
        SetupDialog dialog = new SetupDialog(owner, stateStore, this::reinitializeAfterSetup);
        dialog.show();
    }

    private void checkForUpdatesSilentlyAsync() {
        Thread t = new Thread(() -> {
            UpdateCheckService service = new UpdateCheckService();
            UpdateCheckService.UpdateCheckResult result = service.checkForUpdates();
            if (result.status() == UpdateCheckService.Status.UPDATE_AVAILABLE) {
                Platform.runLater(() -> {
                    updateBadgeButton.setText("Update v" + result.latestVersion() + " available");
                    updateBadgeButton.setOnAction(e -> {
                        try {
                            DesktopFileHelper.openUrl(result.releaseUrl());
                        } catch (IOException ex) {
                            showError("Open Browser", "Could not open release page:\n" + result.releaseUrl());
                        }
                    });
                    updateBadgeButton.setVisible(true);
                    updateBadgeButton.setManaged(true);
                });
            }
        }, "zati-khoji-update-check");
        t.setDaemon(true);
        t.start();
    }

    private void reinitializeAfterSetup() {
        setBusyStatus("Reloading search engine with updated models...");
        engineReady.set(false);
        updateControlsEnabledState();
        indexExecutor.submit(() -> {
            EmbeddingService oldEmbedder = this.embeddingService;
            LuceneIndexService oldLucene = this.luceneIndexService;
            this.embeddingService = null;
            this.luceneIndexService = null;
            this.indexingService = null;
            if (oldEmbedder != null) {
                try {
                    oldEmbedder.close();
                } catch (Exception ignored) {
                }
            }
            if (oldLucene != null) {
                try {
                    oldLucene.close();
                } catch (IOException ignored) {
                }
            }
            initializeAsync();
        });
    }

    private static String buildStartupStatus(
            ModelRegistry.ValidationResult validation,
            FfmpegDiagnostics.CheckResult ffmpegCheck
    ) {
        if (validation.status() == ModelRegistry.ValidationStatus.UNVERIFIED_VERSION) {
            return "Ready (Warning: local model version unverified — check Setup)";
        }
        if (ffmpegCheck.status() == FfmpegDiagnostics.Status.INCOMPATIBLE) {
            return "Ready (Warning: installed FFmpeg failed compatibility check — check Setup)";
        }
        return "Ready";
    }

    private void handleAddFolder() {
        DirectoryChooser chooser = new DirectoryChooser();
        chooser.setTitle("Select Folder to Watch");
        Window owner = getScene() != null ? getScene().getWindow() : null;
        File selected = chooser.showDialog(owner);
        if (selected != null) {
            addRootAsync(selected.toPath());
        }
    }

    private void handleAddDrive() {
        File[] roots = File.listRoots();
        if (roots == null || roots.length == 0) {
            showError("No Drives Found", "No filesystem roots were detected on this system.");
            return;
        }
        List<Path> drivePaths = Arrays.stream(roots)
                .map(File::toPath)
                .map(p -> p.toAbsolutePath().normalize())
                .toList();

        ChoiceDialog<Path> dialog = new ChoiceDialog<>(drivePaths.get(0), drivePaths);
        dialog.setTitle("Add Drive");
        dialog.setHeaderText("Choose a drive to watch");
        dialog.setContentText("Drive:");
        Optional<Path> choice = dialog.showAndWait();
        choice.ifPresent(this::addRootAsync);
    }

    private void addRootAsync(Path rootPath) {
        indexExecutor.submit(() -> {
            try {
                List<Path> updated = stateStore.addWatchedRoot(rootPath);
                Platform.runLater(() -> {
                    watchedRoots.setAll(updated);
                    setIdleStatus("Added location: " + rootPath);
                    refreshEmptyState(null);
                    updateControlsEnabledState();
                });
            } catch (IOException e) {
                LOGGER.error("Failed to save watched root {}", rootPath, e);
                Platform.runLater(() -> showError("Save Error", "Could not save watched location:\n" + e.getMessage()));
            }
        });
    }

    private void handleRemoveSelectedRoot() {
        Path selected = rootsListView.getSelectionModel().getSelectedItem();
        if (selected == null || !engineReady.get()) {
            return;
        }
        setBusyStatus("Removing " + selected + " from index...");
        indexExecutor.submit(() -> {
            try {
                List<Path> updated = stateStore.removeWatchedRoot(selected);
                luceneIndexService.deleteRoot(selected);
                luceneIndexService.commit();
                Platform.runLater(() -> {
                    watchedRoots.setAll(updated);
                    folderProgressByRoot.remove(selected);
                    searchResults.removeIf(r -> r.rootPath().equals(selected));
                    setIdleStatus("Removed location: " + selected);
                    refreshEmptyState(null);
                    updateControlsEnabledState();
                });
            } catch (IOException e) {
                LOGGER.error("Failed to remove watched root {}", selected, e);
                Platform.runLater(() -> {
                    setIdleStatus("Error removing location");
                    showError("Remove Error", "Could not remove watched location:\n" + e.getMessage());
                });
            }
        });
    }

    private void handleIndexAll() {
        if (!engineReady.get() || indexingActive.get()) {
            return;
        }
        List<Path> rootsSnapshot = List.copyOf(watchedRoots);
        if (rootsSnapshot.isEmpty()) {
            showError("No Locations Selected", "Add at least one folder or drive before indexing.");
            return;
        }

        cancelRequested.set(false);
        indexingActive.set(true);
        for (Path root : rootsSnapshot) {
            folderProgressByRoot.put(root, FolderProgressState.queued());
        }
        rootsListView.refresh();
        updateControlsEnabledState();
        setBusyStatus("Starting indexing...");

        indexExecutor.submit(() -> {
            int totalScanned = 0;
            int totalIndexed = 0;
            int totalSkipped = 0;
            try {
                for (Path root : rootsSnapshot) {
                    if (cancelRequested.get()) {
                        Platform.runLater(() -> {
                            folderProgressByRoot.put(root, FolderProgressState.cancelled(0, 0));
                            rootsListView.refresh();
                        });
                        continue;
                    }
                    String rootLabel = root.getFileName() != null
                            ? root.getFileName().toString()
                            : root.toString();

                    Platform.runLater(() -> {
                        folderProgressByRoot.put(root, FolderProgressState.scanning());
                        rootsListView.refresh();
                        statusLabel.setText("Scanning " + rootLabel + "...");
                        progressBar.setVisible(true);
                        progressBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
                    });

                    IndexingProgress rootProgress = indexingService.indexRoot(
                            root,
                            ingestionConfig,
                            cancelRequested::get,
                            progress -> {
                                String fileName = progress.currentFile() != null && progress.currentFile().getFileName() != null
                                        ? progress.currentFile().getFileName().toString()
                                        : "";
                                double fraction = progress.totalFiles() > 0
                                        ? progress.fractionComplete()
                                        : ProgressBar.INDETERMINATE_PROGRESS;
                                int percent = progress.totalFiles() > 0
                                        ? (int) Math.round(progress.fractionComplete() * 100.0)
                                        : 0;
                                String statusMsg = progress.totalFiles() > 0
                                        ? String.format("%s: %d / %d files (%d%%)%s",
                                        rootLabel,
                                        progress.filesScanned(),
                                        progress.totalFiles(),
                                        percent,
                                        fileName.isEmpty() ? "" : " \u2014 " + fileName)
                                        : String.format("%s: no supported files found", rootLabel);

                                FolderProgressState state = FolderProgressState.inProgress(
                                        progress.filesScanned(),
                                        progress.totalFiles(),
                                        fileName
                                );
                                Platform.runLater(() -> {
                                    folderProgressByRoot.put(root, state);
                                    rootsListView.refresh();
                                    statusLabel.setText(statusMsg);
                                    progressBar.setVisible(true);
                                    progressBar.setProgress(fraction);
                                });
                            }
                    );
                    totalScanned += rootProgress.filesScanned();
                    totalIndexed += rootProgress.filesIndexed();
                    totalSkipped += rootProgress.filesSkipped();

                    FolderProgressState doneState = cancelRequested.get()
                            ? FolderProgressState.cancelled(rootProgress.filesScanned(), rootProgress.totalFiles())
                            : FolderProgressState.completed(rootProgress.filesIndexed(), rootProgress.filesSkipped());
                    Platform.runLater(() -> {
                        folderProgressByRoot.put(root, doneState);
                        rootsListView.refresh();
                    });
                }

                final String finalStatus = cancelRequested.get()
                        ? String.format("Indexing cancelled (%d scanned, %d indexed, %d skipped)",
                        totalScanned, totalIndexed, totalSkipped)
                        : String.format("Indexing complete: %d scanned, %d indexed, %d skipped",
                        totalScanned, totalIndexed, totalSkipped);

                Platform.runLater(() -> {
                    indexingActive.set(false);
                    setIdleStatus(finalStatus);
                    refreshEmptyState(null);
                    updateControlsEnabledState();
                });
            } catch (Exception e) {
                LOGGER.error("Indexing failed", e);
                Platform.runLater(() -> {
                    indexingActive.set(false);
                    setIdleStatus("Indexing failed: " + e.getMessage());
                    updateControlsEnabledState();
                    showError("Indexing Error", "An error occurred while indexing:\n" + e.getMessage());
                });
            }
        });
    }

    private void handleCancelIndexing() {
        if (indexingActive.get()) {
            cancelRequested.set(true);
            statusLabel.setText("Cancelling indexing...");
            cancelIndexButton.setDisable(true);
        }
    }

    private void triggerSearch() {
        if (!engineReady.get()) {
            return;
        }
        String query = searchField.getText();
        if (query == null || query.isBlank()) {
            searchResults.clear();
            refreshEmptyState(null);
            return;
        }

        SearchMode mode = modeComboBox.getValue() != null ? modeComboBox.getValue() : SearchMode.SEMANTIC;
        DateFilter dateFilter = dateFilterComboBox.getValue() != null ? dateFilterComboBox.getValue() : DateFilter.ANY_TIME;
        SearchFilter searchFilter = SearchFilter.fromDateFilter(dateFilter);
        int topK = topKComboBox.getValue() != null ? topKComboBox.getValue() : 20;

        if (!indexingActive.get()) {
            setBusyStatus("Searching...");
        }

        searchExecutor.submit(() -> {
            long startNanos = System.nanoTime();
            try {
                List<GroupedSearchResult> groups = luceneIndexService.searchGrouped(
                        query, topK, mode, searchFilter, embeddingService);
                long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos);
                int totalMatches = groups.stream().mapToInt(GroupedSearchResult::matchCount).sum();
                Platform.runLater(() -> {
                    expandedResultFiles.clear();
                    searchResults.setAll(groups);
                    refreshEmptyState(query.trim());
                    if (!indexingActive.get()) {
                        String dateSuffix = dateFilter == DateFilter.ANY_TIME ? "" : " \u2022 " + dateFilter.displayName();
                        setIdleStatus(String.format("Found %d file%s (%d match%s) in %d ms (%s%s)",
                                groups.size(), groups.size() == 1 ? "" : "s",
                                totalMatches, totalMatches == 1 ? "" : "es",
                                elapsedMs, mode, dateSuffix));
                    }
                });
            } catch (Exception e) {
                LOGGER.error("Search failed for query '{}'", query, e);
                Platform.runLater(() -> {
                    if (!indexingActive.get()) {
                        setIdleStatus("Search failed");
                    }
                    showError("Search Error", "Could not execute search:\n" + e.getMessage());
                });
            }
        });
    }

    private void openFileAsync(Path path) {
        searchExecutor.submit(() -> {
            try {
                DesktopFileHelper.openFile(path);
            } catch (Exception e) {
                LOGGER.warn("Failed to open file {}: {}", path, e.getMessage());
                Platform.runLater(() -> showError("Open File Error", "Could not open file:\n" + e.getMessage()));
            }
        });
    }

    private void revealInFolderAsync(Path path) {
        searchExecutor.submit(() -> {
            try {
                DesktopFileHelper.revealInFolder(path);
            } catch (Exception e) {
                LOGGER.warn("Failed to reveal file {}: {}", path, e.getMessage());
                Platform.runLater(() -> showError("Reveal Error", "Could not reveal file in folder:\n" + e.getMessage()));
            }
        });
    }

    private void setBusyStatus(String text) {
        statusLabel.setText(text);
        progressBar.setVisible(true);
        progressBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
    }

    private void setIdleStatus(String text) {
        statusLabel.setText(text);
        progressBar.setProgress(0);
        progressBar.setVisible(false);
    }

    private void refreshEmptyState(String lastQuery) {
        if (!engineReady.get()) {
            emptyStateTitle.setText("Loading offline embedding model...");
            emptyStateSubtitle.setText("Preparing local ONNX runtime and search index.");
        } else if (lastQuery != null && !lastQuery.isBlank()) {
            emptyStateTitle.setText("No matches found");
            emptyStateSubtitle.setText("No indexed documents matched \"" + lastQuery + "\". Try another query or switch search mode.");
        } else if (watchedRoots.isEmpty()) {
            emptyStateTitle.setText("No folders or drives indexed yet");
            emptyStateSubtitle.setText("Add a folder or drive on the left, then click Index All to build your local search index.");
        } else {
            emptyStateTitle.setText("Ready to search");
            emptyStateSubtitle.setText("Enter a keyword or natural-language question above and press Enter.");
        }
    }

    private void updateControlsEnabledState() {
        boolean ready = engineReady.get();
        boolean indexing = indexingActive.get();
        boolean hasSelection = rootsListView.getSelectionModel().getSelectedItem() != null;

        searchField.setDisable(!ready);
        searchButton.setDisable(!ready);
        modeComboBox.setDisable(!ready);
        dateFilterComboBox.setDisable(!ready);
        topKComboBox.setDisable(!ready);

        addFolderButton.setDisable(!ready || indexing);
        addDriveButton.setDisable(!ready || indexing);
        removeRootButton.setDisable(!ready || indexing || !hasSelection);
        indexAllButton.setDisable(!ready || indexing || watchedRoots.isEmpty());
        cancelIndexButton.setDisable(!indexing);
    }

    private void showError(String title, String message) {
        Alert alert = new Alert(Alert.AlertType.ERROR);
        alert.setTitle(title);
        alert.setHeaderText(null);
        alert.setContentText(message);
        alert.showAndWait();
    }

    private record FolderProgressState(String label, double progress, boolean showBar) {
        static FolderProgressState queued() {
            return new FolderProgressState("Queued...", 0.0, false);
        }

        static FolderProgressState scanning() {
            return new FolderProgressState("Scanning files...", ProgressBar.INDETERMINATE_PROGRESS, true);
        }

        static FolderProgressState inProgress(int done, int total, String currentFileName) {
            double frac = total > 0 ? Math.min(1.0, (double) done / total) : ProgressBar.INDETERMINATE_PROGRESS;
            int pct = total > 0 ? (int) Math.round(frac * 100.0) : 0;
            String text = total > 0
                    ? String.format("%d / %d (%d%%)%s", done, total, pct,
                    currentFileName.isEmpty() ? "" : " \u2022 " + currentFileName)
                    : "No supported files";
            return new FolderProgressState(text, frac, total > 0);
        }

        static FolderProgressState completed(int indexed, int skipped) {
            String text = indexed > 0
                    ? String.format("Indexed %d file%s%s",
                    indexed, indexed == 1 ? "" : "s",
                    skipped > 0 ? " (" + skipped + " unchanged)" : "")
                    : (skipped > 0 ? "Up to date (" + skipped + " files)" : "No supported files");
            return new FolderProgressState(text, 1.0, false);
        }

        static FolderProgressState cancelled(int done, int total) {
            String text = total > 0 ? String.format("Cancelled (%d / %d)", done, total) : "Cancelled";
            return new FolderProgressState(text, 0.0, false);
        }
    }

    private final class WatchedRootCell extends ListCell<Path> {

        private final Label nameLabel = new Label();
        private final Label pathLabel = new Label();
        private final Label progressTextLabel = new Label();
        private final ProgressBar miniBar = new ProgressBar(0);
        private final VBox container;

        WatchedRootCell() {
            nameLabel.getStyleClass().add("root-item-name");
            pathLabel.getStyleClass().add("root-item-path");
            progressTextLabel.getStyleClass().add("root-item-progress");
            miniBar.setMaxWidth(Double.MAX_VALUE);
            miniBar.setPrefHeight(8);
            miniBar.getStyleClass().add("root-progress-bar");

            container = new VBox(2, nameLabel, pathLabel, progressTextLabel, miniBar);
            container.setPadding(new Insets(4, 2, 4, 2));
        }

        @Override
        protected void updateItem(Path item, boolean empty) {
            super.updateItem(item, empty);
            if (empty || item == null) {
                setGraphic(null);
                setTooltip(null);
                return;
            }

            String name = item.getFileName() != null ? item.getFileName().toString() : item.toString();
            nameLabel.setText(name);
            pathLabel.setText(item.toString());
            setTooltip(new Tooltip(item.toString()));

            FolderProgressState state = folderProgressByRoot.get(item);
            if (state == null) {
                progressTextLabel.setVisible(false);
                progressTextLabel.setManaged(false);
                miniBar.setVisible(false);
                miniBar.setManaged(false);
            } else {
                progressTextLabel.setText(state.label());
                progressTextLabel.setVisible(true);
                progressTextLabel.setManaged(true);
                miniBar.setProgress(state.progress());
                miniBar.setVisible(state.showBar());
                miniBar.setManaged(state.showBar());
            }

            setGraphic(container);
        }
    }

    private int computeRelevancePercent(SearchResult match) {
        if (match.mode() == SearchMode.SEMANTIC) {
            float clamped = Math.max(0.0f, Math.min(1.0f, match.score()));
            return Math.round(clamped * 100.0f);
        }
        float topScore = searchResults.isEmpty() ? match.score() : searchResults.get(0).score();
        if (topScore <= 0.0f) {
            return 0;
        }
        float ratio = Math.max(0.0f, Math.min(1.0f, match.score() / topScore));
        return Math.max(1, Math.round(ratio * 100.0f));
    }

    private final class GroupedSearchResultCell extends ListCell<GroupedSearchResult> {

        private final Label titleLabel = new Label();
        private final Label relevanceBadge = new Label();
        private final Label matchCountBadge = new Label();
        private final Label pathLabel = new Label();
        private final Label snippetLabel = new Label();
        private final VBox extraMatchesBox = new VBox(8);
        private final Button toggleMatchesButton = new Button();
        private final Button openButton = new Button("Open File");
        private final Button revealButton = new Button("Reveal in Folder");
        private final VBox card;

        GroupedSearchResultCell() {
            titleLabel.getStyleClass().add("result-title");
            relevanceBadge.getStyleClass().add("relevance-badge");
            matchCountBadge.getStyleClass().add("match-count-badge");
            pathLabel.getStyleClass().add("result-path");

            snippetLabel.getStyleClass().add("result-snippet");
            snippetLabel.setWrapText(true);
            snippetLabel.maxWidthProperty().bind(resultsListView.widthProperty().subtract(72));

            extraMatchesBox.getStyleClass().add("extra-matches-box");

            toggleMatchesButton.getStyleClass().add("link-button");
            openButton.getStyleClass().add("secondary-button");
            revealButton.getStyleClass().add("secondary-button");

            Region headerSpacer = new Region();
            HBox.setHgrow(headerSpacer, Priority.ALWAYS);
            HBox headerRow = new HBox(8, titleLabel, headerSpacer, relevanceBadge, matchCountBadge);
            headerRow.setAlignment(Pos.CENTER_LEFT);

            HBox actionRow = new HBox(8, openButton, revealButton, toggleMatchesButton);
            actionRow.setAlignment(Pos.CENTER_LEFT);

            card = new VBox(6, headerRow, pathLabel, snippetLabel, extraMatchesBox, actionRow);
            card.getStyleClass().add("result-card");
        }

        @Override
        protected void updateItem(GroupedSearchResult group, boolean empty) {
            super.updateItem(group, empty);
            if (empty || group == null) {
                setGraphic(null);
                return;
            }

            Path filePath = group.filePath();
            SearchResult best = group.bestMatch();
            String fileName = filePath.getFileName() != null
                    ? filePath.getFileName().toString()
                    : filePath.toString();
            Path parent = filePath.getParent();

            titleLabel.setText(fileName);
            relevanceBadge.setText(computeRelevancePercent(best) + "% match");
            String basePath = parent != null ? parent.toString() : filePath.toString();
            String locationText = best.locationLabel() != null
                    ? basePath + "  \u2022  " + best.locationLabel()
                    : basePath;
            pathLabel.setText(locationText);
            snippetLabel.setText(best.snippet());

            int extraCount = group.matchCount() - 1;
            if (extraCount > 0) {
                matchCountBadge.setText(group.matchCount() + " matches");
                matchCountBadge.setVisible(true);
                matchCountBadge.setManaged(true);

                boolean expanded = expandedResultFiles.contains(filePath);
                toggleMatchesButton.setVisible(true);
                toggleMatchesButton.setManaged(true);
                toggleMatchesButton.setText(expanded
                        ? "Hide extra matches"
                        : "Show " + extraCount + " more match" + (extraCount == 1 ? "" : "es"));
                toggleMatchesButton.setOnAction(e -> {
                    if (expandedResultFiles.contains(filePath)) {
                        expandedResultFiles.remove(filePath);
                    } else {
                        expandedResultFiles.add(filePath);
                    }
                    resultsListView.refresh();
                });

                extraMatchesBox.getChildren().clear();
                if (expanded) {
                    List<SearchResult> extras = group.allMatches().subList(1, group.allMatches().size());
                    for (SearchResult extra : extras) {
                        VBox itemBox = new VBox(2);
                        itemBox.getStyleClass().add("extra-match-item");
                        String extraPct = computeRelevancePercent(extra) + "%";
                        String metaText = extra.locationLabel() != null
                                ? extra.locationLabel() + "  \u2022  " + extraPct
                                : extraPct;
                        Label locLabel = new Label(metaText);
                        locLabel.getStyleClass().add("extra-match-location");
                        itemBox.getChildren().add(locLabel);
                        Label extraSnippet = new Label(extra.snippet());
                        extraSnippet.getStyleClass().add("result-snippet");
                        extraSnippet.setWrapText(true);
                        extraSnippet.maxWidthProperty().bind(resultsListView.widthProperty().subtract(96));
                        itemBox.getChildren().add(extraSnippet);
                        extraMatchesBox.getChildren().add(itemBox);
                    }
                    extraMatchesBox.setVisible(true);
                    extraMatchesBox.setManaged(true);
                } else {
                    extraMatchesBox.setVisible(false);
                    extraMatchesBox.setManaged(false);
                }
            } else {
                matchCountBadge.setVisible(false);
                matchCountBadge.setManaged(false);
                toggleMatchesButton.setVisible(false);
                toggleMatchesButton.setManaged(false);
                extraMatchesBox.getChildren().clear();
                extraMatchesBox.setVisible(false);
                extraMatchesBox.setManaged(false);
            }

            openButton.setOnAction(e -> openFileAsync(filePath));
            revealButton.setOnAction(e -> revealInFolderAsync(filePath));

            setGraphic(card);
        }
    }
}
