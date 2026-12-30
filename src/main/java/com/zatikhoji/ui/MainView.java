package com.zatikhoji.ui;

import com.zatikhoji.core.config.AppStateStore;
import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.config.UserSettings;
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
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.control.Tooltip;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.image.PixelFormat;
import javafx.scene.image.WritableImage;
import javafx.scene.input.Dragboard;
import javafx.scene.input.KeyCode;
import javafx.scene.input.KeyCodeCombination;
import javafx.scene.input.KeyCombination;
import javafx.scene.input.TransferMode;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;
import javafx.scene.shape.Rectangle;
import javafx.scene.text.Text;
import javafx.scene.text.TextFlow;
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
    private volatile UserSettings userSettings;
    private volatile IngestionConfig ingestionConfig;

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

    private enum ResultTypeFilter {
        ALL("All"),
        DOCS("Docs"),
        IMAGES("Images"),
        AUDIO("Audio"),
        VIDEO("Video"),
        EMAILS("Emails");

        private final String label;

        ResultTypeFilter(String label) {
            this.label = label;
        }

        String label() {
            return label;
        }
    }

    private final TextField searchField = new TextField();
    private final Button clearSearchButton = new Button("\u2715");
    private final Button searchButton = new Button("Search");
    private final ComboBox<SearchMode> modeComboBox = new ComboBox<>();
    private final ComboBox<DateFilter> dateFilterComboBox = new ComboBox<>();
    private final ToggleGroup typeFilterGroup = new ToggleGroup();
    private ResultTypeFilter activeTypeFilter = ResultTypeFilter.ALL;
    private List<GroupedSearchResult> unfilteredSearchResults = List.of();
    private final HBox searchFilterBar = new HBox(6);

    private final ListView<Path> rootsListView = new ListView<>(watchedRoots);
    private final Button addFolderButton = new Button("Add Folder");
    private final Button addDriveButton = new Button("Add Drive");
    private final Button removeRootButton = new Button("Remove");
    private final Button indexAllButton = new Button("Index All");
    private final Button cancelIndexButton = new Button("Cancel");

    private final ToggleGroup centerTabGroup = new ToggleGroup();
    private final ToggleButton searchTabButton = new ToggleButton("Search Results");
    private final ToggleButton activityTabButton = new ToggleButton("Indexing Activity");
    private final ListView<GroupedSearchResult> resultsListView = new ListView<>(searchResults);
    private final IndexingActivityView indexingActivityView = new IndexingActivityView();
    private final Label emptyStateTitle = new Label("Loading offline embedding model...");
    private final Label emptyStateSubtitle = new Label("Preparing local ONNX runtime and search index.");
    private final Button emptyStateAddFolderButton = new Button("Add Your First Folder");
    private String lastExecutedQuery = "";
    private final Map<Path, Image> thumbnailCache = java.util.Collections.synchronizedMap(
            new java.util.LinkedHashMap<>(64, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<Path, Image> eldest) {
                    return size() > 64;
                }
            });

    private final Label statusLabel = new Label("Loading offline embedding model...");
    private final Label modelBadgeLabel = new Label("embeddinggemma-2 \u2022 Offline");
    private final Button updateBadgeButton = new Button("Update Available");
    private final Button settingsButton = new Button("Settings");
    private final Button setupButton = new Button("Setup");
    private final ProgressBar progressBar = new ProgressBar(ProgressBar.INDETERMINATE_PROGRESS);

    public MainView(AppStateStore stateStore) {
        this(stateStore, null);
    }

    public MainView(AppStateStore stateStore, IngestionConfig ingestionConfig) {
        this.stateStore = Objects.requireNonNull(stateStore, "stateStore must not be null");
        this.userSettings = stateStore.loadSettings();
        this.ingestionConfig = ingestionConfig != null ? ingestionConfig : this.userSettings.toIngestionConfig();

        this.indexExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "zati-khoji-index-worker");
            t.setDaemon(true);
            t.setPriority(Thread.MIN_PRIORITY);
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

        sceneProperty().addListener((obs, oldScene, newScene) -> {
            if (newScene != null) {
                newScene.getAccelerators().put(
                        new KeyCodeCombination(KeyCode.K, KeyCombination.SHORTCUT_DOWN),
                        () -> {
                            searchField.requestFocus();
                            searchField.selectAll();
                        }
                );
            }
        });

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

                EmbeddingGemma2Service gemmaEmbedder = new EmbeddingGemma2Service(
                        modelsDir,
                        userSettings,
                        msg -> Platform.runLater(() -> statusLabel.setText(msg))
                );
                gemmaEmbedder.setProviderListener(provider ->
                        Platform.runLater(() -> updateModelBadge(gemmaEmbedder)));
                EmbeddingService embedder = gemmaEmbedder;
                LuceneIndexService lucene = new LuceneIndexService(stateStore.getIndexDir(embedder.modelId()));
                IndexingService indexer = new IndexingService(lucene, embedder);

                this.embeddingService = embedder;
                this.luceneIndexService = lucene;
                this.indexingService = indexer;
                this.engineReady.set(true);

                String startupStatus = buildStartupStatus(validation, ffmpegCheck);

                Platform.runLater(() -> {
                    watchedRoots.setAll(savedRoots);
                    updateModelBadge(embedder);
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

        searchField.setPromptText("Search your local files... (Ctrl+K)");
        searchField.getStyleClass().add("search-field");
        searchField.setOnAction(e -> triggerSearch());

        clearSearchButton.getStyleClass().add("search-clear-button");
        clearSearchButton.setTooltip(new Tooltip("Clear search"));
        clearSearchButton.setVisible(false);
        clearSearchButton.setManaged(false);
        clearSearchButton.setOnAction(e -> {
            searchField.clear();
            lastExecutedQuery = "";
            unfilteredSearchResults = List.of();
            searchResults.clear();
            refreshEmptyState(null);
            searchField.requestFocus();
        });
        searchField.textProperty().addListener((obs, oldVal, newVal) -> {
            boolean hasText = newVal != null && !newVal.isEmpty();
            clearSearchButton.setVisible(hasText);
            clearSearchButton.setManaged(hasText);
        });

        StackPane searchInputStack = new StackPane(searchField, clearSearchButton);
        StackPane.setAlignment(clearSearchButton, Pos.CENTER_RIGHT);
        StackPane.setMargin(clearSearchButton, new Insets(0, 6, 0, 0));
        HBox.setHgrow(searchInputStack, Priority.ALWAYS);

        searchButton.getStyleClass().add("accent-button");
        searchButton.setOnAction(e -> triggerSearch());

        HBox topBar = new HBox(12, brandBox, searchInputStack, searchButton);
        topBar.setAlignment(Pos.CENTER_LEFT);
        topBar.getStyleClass().add("top-bar");
        return topBar;
    }

    private VBox buildSidebar() {
        Label title = new Label("Folders & Drives");
        title.getStyleClass().add("section-title");

        rootsListView.getStyleClass().add("roots-list");
        Label emptyRootsHint = new Label("No locations added.\nDrag & drop folders here.");
        emptyRootsHint.getStyleClass().add("root-item-path");
        emptyRootsHint.setStyle("-fx-text-alignment: center;");
        rootsListView.setPlaceholder(emptyRootsHint);
        rootsListView.setCellFactory(lv -> new WatchedRootCell());
        rootsListView.getSelectionModel().selectedItemProperty().addListener(
                (obs, oldVal, newVal) -> updateControlsEnabledState());
        configureSidebarDragAndDrop();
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

    private void configureSidebarDragAndDrop() {
        rootsListView.setOnDragOver(event -> {
            if (!engineReady.get() || indexingActive.get()) {
                return;
            }
            Dragboard db = event.getDragboard();
            if (db.hasFiles() && db.getFiles().stream().anyMatch(File::isDirectory)) {
                event.acceptTransferModes(TransferMode.COPY);
                if (!rootsListView.getStyleClass().contains("drag-over")) {
                    rootsListView.getStyleClass().add("drag-over");
                }
            }
            event.consume();
        });
        rootsListView.setOnDragExited(event -> {
            rootsListView.getStyleClass().remove("drag-over");
            event.consume();
        });
        rootsListView.setOnDragDropped(event -> {
            rootsListView.getStyleClass().remove("drag-over");
            Dragboard db = event.getDragboard();
            boolean success = false;
            if (db.hasFiles()) {
                for (File f : db.getFiles()) {
                    if (f.isDirectory()) {
                        addRootAsync(f.toPath());
                        success = true;
                    }
                }
            }
            event.setDropCompleted(success);
            event.consume();
        });
    }

    private VBox buildCenterResults() {
        emptyStateTitle.getStyleClass().add("empty-state-title");
        emptyStateSubtitle.getStyleClass().add("empty-state-subtitle");
        emptyStateSubtitle.setWrapText(true);
        emptyStateSubtitle.setMaxWidth(440);
        emptyStateSubtitle.setStyle("-fx-text-alignment: center;");

        emptyStateAddFolderButton.getStyleClass().add("accent-button");
        emptyStateAddFolderButton.setOnAction(e -> handleAddFolder());
        emptyStateAddFolderButton.setVisible(false);
        emptyStateAddFolderButton.setManaged(false);

        VBox placeholder = new VBox(10);
        try (var iconStream = MainView.class.getResourceAsStream("/com/zatikhoji/ui/app-icon.png")) {
            if (iconStream != null) {
                ImageView emptyIcon = new ImageView(new Image(iconStream, 64, 64, true, true));
                emptyIcon.setFitWidth(56);
                emptyIcon.setFitHeight(56);
                emptyIcon.setOpacity(0.88);
                placeholder.getChildren().add(emptyIcon);
            }
        } catch (Exception ignored) {
        }
        placeholder.getChildren().addAll(
                emptyStateTitle, emptyStateSubtitle, emptyStateAddFolderButton);
        placeholder.setAlignment(Pos.CENTER);
        placeholder.setPadding(new Insets(36));

        resultsListView.setPlaceholder(placeholder);
        resultsListView.getStyleClass().add("results-list");
        resultsListView.setCellFactory(lv -> new GroupedSearchResultCell());

        // Slim filter bar for Search Results (File-type chips + plain-English mode & date)
        for (ResultTypeFilter filter : ResultTypeFilter.values()) {
            ToggleButton chip = new ToggleButton(filter.label());
            chip.setToggleGroup(typeFilterGroup);
            chip.setSelected(filter == ResultTypeFilter.ALL);
            chip.getStyleClass().add("filter-chip");
            chip.setOnAction(e -> {
                if (!chip.isSelected()) {
                    chip.setSelected(true);
                    return;
                }
                activeTypeFilter = filter;
                applyResultTypeFilter();
            });
            searchFilterBar.getChildren().add(chip);
        }

        modeComboBox.setItems(FXCollections.observableArrayList(SearchMode.values()));
        modeComboBox.setValue(SearchMode.SEMANTIC);
        modeComboBox.getStyleClass().add("filter-combo");
        modeComboBox.setTooltip(new Tooltip("Search mode"));
        modeComboBox.setOnAction(e -> {
            if (searchField.getText() != null && !searchField.getText().isBlank()) {
                triggerSearch();
            }
        });

        dateFilterComboBox.setItems(FXCollections.observableArrayList(DateFilter.values()));
        dateFilterComboBox.setValue(DateFilter.ANY_TIME);
        dateFilterComboBox.getStyleClass().add("filter-combo");
        dateFilterComboBox.setTooltip(new Tooltip("Filter by modified date"));
        dateFilterComboBox.setOnAction(e -> {
            if (searchField.getText() != null && !searchField.getText().isBlank()) {
                triggerSearch();
            }
        });

        Region filterSpacer = new Region();
        HBox.setHgrow(filterSpacer, Priority.ALWAYS);
        searchFilterBar.getChildren().addAll(filterSpacer, modeComboBox, dateFilterComboBox);
        searchFilterBar.setAlignment(Pos.CENTER_LEFT);
        searchFilterBar.getStyleClass().add("search-filter-bar");

        VBox searchResultsPane = new VBox(searchFilterBar, resultsListView);
        VBox.setVgrow(resultsListView, Priority.ALWAYS);

        searchTabButton.setToggleGroup(centerTabGroup);
        searchTabButton.setSelected(true);
        searchTabButton.getStyleClass().add("center-tab");
        searchTabButton.setOnAction(e -> showSearchTab());

        activityTabButton.setToggleGroup(centerTabGroup);
        activityTabButton.getStyleClass().add("center-tab");
        activityTabButton.setOnAction(e -> showActivityTab());

        HBox tabBar = new HBox(6, searchTabButton, activityTabButton);
        tabBar.setAlignment(Pos.CENTER_LEFT);
        tabBar.getStyleClass().add("center-tab-bar");

        indexingActivityView.setVisible(false);
        indexingActivityView.setManaged(false);

        StackPane centerStack = new StackPane(searchResultsPane, indexingActivityView);
        VBox.setVgrow(centerStack, Priority.ALWAYS);

        return new VBox(tabBar, centerStack);
    }

    private void updateModelBadge(EmbeddingService embedder) {
        if (embedder == null) {
            return;
        }
        List<String> modalities = new java.util.ArrayList<>();
        modalities.add("Text");
        if (embedder.supportsVision()) {
            modalities.add("Vision");
        }
        if (embedder.supportsAudio()) {
            modalities.add("Audio");
        }
        String provider = embedder.activeExecutionProvider();
        String fullInfo = "EmbeddingGemma 2 (" + String.join(" + ", modalities)
                + ") \u2022 " + provider + " \u2022 100% Offline";
        modelBadgeLabel.setText("Gemma 2 \u2022 " + provider + " \u2022 Offline");
        modelBadgeLabel.setTooltip(new Tooltip(fullInfo));
    }

    private void showSearchTab() {
        searchTabButton.setSelected(true);
        searchFilterBar.setVisible(true);
        searchFilterBar.setManaged(true);
        resultsListView.setVisible(true);
        resultsListView.setManaged(true);
        indexingActivityView.setVisible(false);
        indexingActivityView.setManaged(false);
    }

    private void showActivityTab() {
        activityTabButton.setSelected(true);
        searchFilterBar.setVisible(false);
        searchFilterBar.setManaged(false);
        resultsListView.setVisible(false);
        resultsListView.setManaged(false);
        indexingActivityView.setVisible(true);
        indexingActivityView.setManaged(true);
    }

    private HBox buildStatusBar() {
        statusLabel.getStyleClass().add("status-text");
        statusLabel.setMinWidth(0);
        statusLabel.setMaxWidth(Double.MAX_VALUE);
        HBox.setHgrow(statusLabel, Priority.SOMETIMES);

        progressBar.setPrefWidth(130);
        progressBar.setMinWidth(90);
        progressBar.setMaxHeight(12);

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);

        modelBadgeLabel.getStyleClass().add("model-badge");
        modelBadgeLabel.setMinWidth(Region.USE_PREF_SIZE);

        updateBadgeButton.getStyleClass().add("update-available-button");
        updateBadgeButton.setMinWidth(Region.USE_PREF_SIZE);
        updateBadgeButton.setVisible(false);
        updateBadgeButton.setManaged(false);
        updateBadgeButton.setTooltip(new Tooltip("A newer version of Zati-Khoji is available on GitHub"));

        settingsButton.getStyleClass().add("status-action-button");
        settingsButton.setMinWidth(Region.USE_PREF_SIZE);
        settingsButton.setTooltip(new Tooltip("Hardware acceleration, CPU usage, search relevance & file size limits"));
        settingsButton.setOnAction(e -> openSettingsDialog());

        setupButton.getStyleClass().add("status-action-button");
        setupButton.setMinWidth(Region.USE_PREF_SIZE);
        setupButton.setTooltip(new Tooltip("Download AI models, verify FFmpeg & check for updates"));
        setupButton.setOnAction(e -> openSetupDialog());

        HBox statusBar = new HBox(10, statusLabel, progressBar, spacer, updateBadgeButton, modelBadgeLabel, settingsButton, setupButton);
        statusBar.setAlignment(Pos.CENTER_LEFT);
        statusBar.getStyleClass().add("status-bar");
        return statusBar;
    }

    private void openSetupDialog() {
        Window owner = getScene() != null ? getScene().getWindow() : null;
        SetupDialog dialog = new SetupDialog(owner, stateStore, this::reinitializeAfterSetup);
        dialog.show();
    }

    private void openSettingsDialog() {
        Window owner = getScene() != null ? getScene().getWindow() : null;
        EmbeddingService embedder = this.embeddingService;
        String activeProvider = embedder != null ? embedder.activeExecutionProvider() : "CPU";
        UserSettings previous = this.userSettings;

        SettingsDialog dialog = new SettingsDialog(owner, stateStore, activeProvider, updated -> {
            this.userSettings = updated;
            this.ingestionConfig = updated.toIngestionConfig();
            if (this.embeddingService instanceof EmbeddingGemma2Service gemma) {
                gemma.setRelevanceStrictness(updated.relevanceStrictness());
            }
            boolean engineOptionsChanged = previous.executionMode() != updated.executionMode()
                    || previous.cpuUsageProfile() != updated.cpuUsageProfile();
            if (engineOptionsChanged && engineReady.get() && !indexingActive.get()) {
                reinitializeAfterSetup();
            } else {
                setIdleStatus("Settings saved.");
            }
        });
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
        indexRoots(List.copyOf(watchedRoots));
    }

    private void indexRoots(List<Path> rootsSnapshot) {
        if (!engineReady.get() || indexingActive.get()) {
            return;
        }
        if (rootsSnapshot == null || rootsSnapshot.isEmpty()) {
            showError("No Locations Selected", "Add at least one folder or drive before indexing.");
            return;
        }

        cancelRequested.set(false);
        indexingActive.set(true);
        for (Path root : rootsSnapshot) {
            folderProgressByRoot.put(root, FolderProgressState.queued());
        }
        rootsListView.refresh();
        indexingActivityView.beginSession(rootsSnapshot);
        activityTabButton.setText("Indexing Activity \u25CF");
        showActivityTab();
        updateControlsEnabledState();
        setBusyStatus("Starting indexing...");

        indexExecutor.submit(() -> {
            int totalScanned = 0;
            int totalIndexed = 0;
            int totalSkipped = 0;
            List<com.zatikhoji.core.ingestion.FileScanner.SkippedOversizedFile> allOversized = new java.util.ArrayList<>();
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
                                String detail = progress.currentDetail();
                                String fileDisplay = (!fileName.isEmpty() && detail != null && !detail.isBlank())
                                        ? fileName + " (" + detail + ")"
                                        : fileName;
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
                                        fileDisplay.isEmpty() ? "" : " \u2014 " + fileDisplay)
                                        : String.format("%s: no supported files found", rootLabel);

                                FolderProgressState state = FolderProgressState.inProgress(
                                        progress.filesScanned(),
                                        progress.totalFiles(),
                                        fileDisplay
                                );
                                Platform.runLater(() -> {
                                    folderProgressByRoot.put(root, state);
                                    rootsListView.refresh();
                                    statusLabel.setText(statusMsg);
                                    progressBar.setVisible(true);
                                    progressBar.setProgress(fraction);
                                });
                            },
                            scanProgress -> {
                                String scanStatus = String.format(
                                        "Scanning %s: %,d folders checked, %,d files found...",
                                        rootLabel, scanProgress.directoriesVisited(), scanProgress.filesFound());
                                Platform.runLater(() -> {
                                    statusLabel.setText(scanStatus);
                                    indexingActivityView.onScanProgress(root, scanProgress);
                                });
                            },
                            initialEvents -> Platform.runLater(() -> indexingActivityView.onFilesDiscovered(initialEvents)),
                            fileEvent -> Platform.runLater(() -> indexingActivityView.onFileEvent(fileEvent))
                    );
                    totalScanned += rootProgress.filesScanned();
                    totalIndexed += rootProgress.filesIndexed();
                    totalSkipped += rootProgress.filesSkipped();
                    allOversized.addAll(rootProgress.skippedOversized());

                    FolderProgressState doneState = cancelRequested.get()
                            ? FolderProgressState.cancelled(rootProgress.filesScanned(), rootProgress.totalFiles())
                            : FolderProgressState.completed(rootProgress.filesIndexed(), rootProgress.filesSkipped());
                    Platform.runLater(() -> {
                        folderProgressByRoot.put(root, doneState);
                        rootsListView.refresh();
                    });
                }

                String oversizedSuffix = allOversized.isEmpty()
                        ? ""
                        : String.format(", %d skipped (size limit)", allOversized.size());
                final String finalStatus = cancelRequested.get()
                        ? String.format("Indexing cancelled (%d scanned, %d indexed, %d skipped%s)",
                        totalScanned, totalIndexed, totalSkipped, oversizedSuffix)
                        : String.format("Indexing complete: %d scanned, %d indexed, %d skipped%s",
                        totalScanned, totalIndexed, totalSkipped, oversizedSuffix);
                final List<com.zatikhoji.core.ingestion.FileScanner.SkippedOversizedFile> oversizedSnapshot =
                        List.copyOf(allOversized);

                Platform.runLater(() -> {
                    indexingActive.set(false);
                    activityTabButton.setText("Indexing Activity");
                    setIdleStatus(finalStatus);
                    refreshEmptyState(null);
                    updateControlsEnabledState();
                });
            } catch (Exception e) {
                LOGGER.error("Indexing failed", e);
                Platform.runLater(() -> {
                    indexingActive.set(false);
                    activityTabButton.setText("Indexing Activity");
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
        showSearchTab();
        String query = searchField.getText();
        if (query == null || query.isBlank()) {
            lastExecutedQuery = "";
            searchResults.clear();
            refreshEmptyState(null);
            return;
        }
        lastExecutedQuery = query.trim();

        SearchMode mode = modeComboBox.getValue() != null ? modeComboBox.getValue() : SearchMode.SEMANTIC;
        DateFilter dateFilter = dateFilterComboBox.getValue() != null ? dateFilterComboBox.getValue() : DateFilter.ANY_TIME;
        SearchFilter searchFilter = SearchFilter.fromDateFilter(dateFilter);
        int topK = userSettings.maxSearchResults();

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
                    unfilteredSearchResults = groups;
                    applyResultTypeFilter();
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

    private void showOversizedFilesNotice(
            List<com.zatikhoji.core.ingestion.FileScanner.SkippedOversizedFile> oversizedFiles
    ) {
        StringBuilder sb = new StringBuilder();
        sb.append("The following Office or Image files exceeded Zati-Khoji's memory-safety size limits ")
                .append("(50 MB images, 100 MB Word/Outlook, 200 MB PowerPoint) and were skipped:\n\n");
        int maxToShow = Math.min(oversizedFiles.size(), 10);
        for (int i = 0; i < maxToShow; i++) {
            var item = oversizedFiles.get(i);
            double sizeMb = item.fileSizeBytes() / (1024.0 * 1024.0);
            double limitMb = item.maxAllowedBytes() / (1024.0 * 1024.0);
            String name = item.filePath().getFileName() != null
                    ? item.filePath().getFileName().toString()
                    : item.filePath().toString();
            sb.append(String.format(java.util.Locale.ROOT, "\u2022 %s (%.1f MB > %.0f MB limit)\n",
                    name, sizeMb, limitMb));
        }
        if (oversizedFiles.size() > maxToShow) {
            sb.append("...and ").append(oversizedFiles.size() - maxToShow).append(" more.");
        }

        Alert alert = new Alert(Alert.AlertType.INFORMATION);
        alert.setTitle("Oversized Files Skipped");
        alert.setHeaderText(oversizedFiles.size() + " file(s) skipped due to size limits");
        alert.setContentText(sb.toString());
        Window owner = getScene() != null ? getScene().getWindow() : null;
        if (owner != null) {
            alert.initOwner(owner);
        }
        alert.show();
    }

    private void applyResultTypeFilter() {
        List<GroupedSearchResult> filtered = unfilteredSearchResults.stream()
                .filter(g -> matchesResultTypeFilter(g.filePath(), activeTypeFilter))
                .toList();
        searchResults.setAll(filtered);
        refreshEmptyState(lastExecutedQuery);
    }

    private static boolean matchesResultTypeFilter(Path filePath, ResultTypeFilter filter) {
        if (filter == ResultTypeFilter.ALL) {
            return true;
        }
        String name = filePath != null && filePath.getFileName() != null
                ? filePath.getFileName().toString()
                : "";
        FileTypeBadge badge = classifyFileType(name);
        return switch (filter) {
            case ALL -> true;
            case DOCS -> badge.label().equals("PDF") || badge.label().equals("DOC")
                    || badge.label().equals("PPT") || badge.label().equals("TEXT");
            case IMAGES -> badge.label().equals("IMG");
            case AUDIO -> badge.label().equals("AUDIO");
            case VIDEO -> badge.label().equals("VIDEO");
            case EMAILS -> badge.label().equals("EMAIL");
        };
    }

    private void refreshEmptyState(String lastQuery) {
        boolean showAddCta = false;

        if (!engineReady.get()) {
            emptyStateTitle.setText("Loading offline embedding model...");
            emptyStateSubtitle.setText("Preparing local ONNX runtime and search index.");
        } else if (lastQuery != null && !lastQuery.isBlank()) {
            emptyStateTitle.setText("No matches found");
            String filterNote = activeTypeFilter == ResultTypeFilter.ALL
                    ? ""
                    : " in " + activeTypeFilter.label();
            emptyStateSubtitle.setText("No indexed documents matched \"" + lastQuery + "\"" + filterNote
                    + ". Try another query or switch filter/mode.");
        } else if (watchedRoots.isEmpty()) {
            emptyStateTitle.setText("Welcome to Zati Khoji");
            emptyStateSubtitle.setText("Add a folder or drive (or drag & drop one onto the left sidebar), then click Index All to search privately offline.");
            showAddCta = true;
        } else {
            emptyStateTitle.setText("Ready to search your local files");
            emptyStateSubtitle.setText("Type a keyword or plain-language question above and press Enter.");
        }

        emptyStateAddFolderButton.setVisible(showAddCta);
        emptyStateAddFolderButton.setManaged(showAddCta);
    }

    private void updateControlsEnabledState() {
        boolean ready = engineReady.get();
        boolean indexing = indexingActive.get();
        boolean hasSelection = rootsListView.getSelectionModel().getSelectedItem() != null;

        searchField.setDisable(!ready);
        searchButton.setDisable(!ready);
        modeComboBox.setDisable(!ready);
        dateFilterComboBox.setDisable(!ready);

        addFolderButton.setDisable(!ready || indexing);
        addDriveButton.setDisable(!ready || indexing);
        removeRootButton.setDisable(!ready || indexing || !hasSelection);
        indexAllButton.setDisable(!ready || indexing || watchedRoots.isEmpty());
        cancelIndexButton.setDisable(!indexing);
        rootsListView.refresh();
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
        private final Button reindexRootButton = new Button("\u21BB");
        private final VBox container;

        WatchedRootCell() {
            nameLabel.getStyleClass().add("root-item-name");
            pathLabel.getStyleClass().add("root-item-path");
            progressTextLabel.getStyleClass().add("root-item-progress");
            miniBar.setMaxWidth(Double.MAX_VALUE);
            miniBar.setPrefHeight(8);
            miniBar.getStyleClass().add("root-progress-bar");

            reindexRootButton.getStyleClass().add("root-reindex-button");
            reindexRootButton.setTooltip(new Tooltip("Re-index only this folder"));
            reindexRootButton.setMinWidth(Region.USE_PREF_SIZE);

            Region spacer = new Region();
            HBox.setHgrow(spacer, Priority.ALWAYS);
            HBox topRow = new HBox(6, nameLabel, spacer, reindexRootButton);
            topRow.setAlignment(Pos.CENTER_LEFT);

            container = new VBox(2, topRow, pathLabel, progressTextLabel, miniBar);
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

            reindexRootButton.setDisable(!engineReady.get() || indexingActive.get());
            reindexRootButton.setOnAction(e -> indexRoots(List.of(item)));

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

    private record FileTypeBadge(String label, String styleClass, boolean isImage) {
    }

    private static FileTypeBadge classifyFileType(String fileName) {
        String lower = fileName != null ? fileName.toLowerCase(java.util.Locale.ROOT) : "";
        if (lower.endsWith(".pdf")) {
            return new FileTypeBadge("PDF", "ftype-pdf", false);
        }
        if (lower.endsWith(".docx") || lower.endsWith(".doc") || lower.endsWith(".odt")
                || lower.endsWith(".rtf") || lower.endsWith(".pages") || lower.endsWith(".epub")) {
            return new FileTypeBadge("DOC", "ftype-doc", false);
        }
        if (lower.endsWith(".pptx") || lower.endsWith(".ppt") || lower.endsWith(".odp")) {
            return new FileTypeBadge("PPT", "ftype-ppt", false);
        }
        if (lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")
                || lower.endsWith(".gif") || lower.endsWith(".bmp") || lower.endsWith(".webp")
                || lower.endsWith(".tif") || lower.endsWith(".tiff")) {
            return new FileTypeBadge("IMG", "ftype-img", true);
        }
        if (lower.endsWith(".wav") || lower.endsWith(".mp3") || lower.endsWith(".m4a")
                || lower.endsWith(".aac") || lower.endsWith(".ogg") || lower.endsWith(".flac")) {
            return new FileTypeBadge("AUDIO", "ftype-audio", false);
        }
        if (lower.endsWith(".mp4") || lower.endsWith(".mkv") || lower.endsWith(".mov")
                || lower.endsWith(".webm") || lower.endsWith(".avi")) {
            return new FileTypeBadge("VIDEO", "ftype-video", false);
        }
        if (lower.endsWith(".eml") || lower.endsWith(".msg") || lower.endsWith(".mbox")) {
            return new FileTypeBadge("EMAIL", "ftype-email", false);
        }
        return new FileTypeBadge("TEXT", "ftype-text", false);
    }

    private void populateHighlightedSnippet(TextFlow flow, String snippet, String query) {
        flow.getChildren().clear();
        if (snippet == null || snippet.isEmpty()) {
            return;
        }
        if (query == null || query.isBlank()) {
            Text t = new Text(snippet);
            t.getStyleClass().add("result-snippet");
            flow.getChildren().add(t);
            return;
        }

        List<String> terms = java.util.Arrays.stream(query.split("[^\\p{L}\\p{N}]+"))
                .map(String::trim)
                .filter(s -> s.length() >= 3)
                .distinct()
                .toList();
        if (terms.isEmpty()) {
            Text t = new Text(snippet);
            t.getStyleClass().add("result-snippet");
            flow.getChildren().add(t);
            return;
        }

        StringBuilder regex = new StringBuilder("(?i)(");
        for (int i = 0; i < terms.size(); i++) {
            if (i > 0) {
                regex.append('|');
            }
            regex.append(java.util.regex.Pattern.quote(terms.get(i)));
        }
        regex.append(')');

        java.util.regex.Matcher matcher = java.util.regex.Pattern.compile(regex.toString()).matcher(snippet);
        int lastEnd = 0;
        while (matcher.find()) {
            if (matcher.start() > lastEnd) {
                Text plain = new Text(snippet.substring(lastEnd, matcher.start()));
                plain.getStyleClass().add("result-snippet");
                flow.getChildren().add(plain);
            }
            Text hit = new Text(snippet.substring(matcher.start(), matcher.end()));
            hit.getStyleClass().add("snippet-highlight");
            flow.getChildren().add(hit);
            lastEnd = matcher.end();
        }
        if (lastEnd < snippet.length()) {
            Text tail = new Text(snippet.substring(lastEnd));
            tail.getStyleClass().add("result-snippet");
            flow.getChildren().add(tail);
        }
    }

    private void loadThumbnailInto(Path imagePath, ImageView targetView) {
        Image cached = thumbnailCache.get(imagePath);
        if (cached != null) {
            targetView.setImage(cached);
            return;
        }
        targetView.setImage(null);
        String lower = imagePath.getFileName() != null
                ? imagePath.getFileName().toString().toLowerCase(java.util.Locale.ROOT)
                : "";
        if (lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")
                || lower.endsWith(".gif") || lower.endsWith(".bmp")) {
            Image fxImg = new Image(imagePath.toUri().toString(), 96, 72, true, true, true);
            thumbnailCache.put(imagePath, fxImg);
            targetView.setImage(fxImg);
            return;
        }
        // WebP / TIFF decoded off the FX thread via ImageIO + TwelveMonkeys
        searchExecutor.submit(() -> {
            try {
                java.awt.image.BufferedImage awtImg = javax.imageio.ImageIO.read(imagePath.toFile());
                if (awtImg == null) {
                    return;
                }
                int srcW = awtImg.getWidth();
                int srcH = awtImg.getHeight();
                double scale = Math.min(96.0 / Math.max(1, srcW), 72.0 / Math.max(1, srcH));
                int dstW = Math.max(1, (int) Math.round(srcW * scale));
                int dstH = Math.max(1, (int) Math.round(srcH * scale));
                java.awt.image.BufferedImage scaled = new java.awt.image.BufferedImage(
                        dstW, dstH, java.awt.image.BufferedImage.TYPE_INT_ARGB);
                java.awt.Graphics2D g2 = scaled.createGraphics();
                g2.setRenderingHint(java.awt.RenderingHints.KEY_INTERPOLATION,
                        java.awt.RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g2.drawImage(awtImg, 0, 0, dstW, dstH, null);
                g2.dispose();

                int[] argb = new int[dstW * dstH];
                scaled.getRGB(0, 0, dstW, dstH, argb, 0, dstW);
                WritableImage fxImg = new WritableImage(dstW, dstH);
                fxImg.getPixelWriter().setPixels(0, 0, dstW, dstH, PixelFormat.getIntArgbInstance(), argb, 0, dstW);
                thumbnailCache.put(imagePath, fxImg);
                Platform.runLater(() -> {
                    if (imagePath.equals(targetView.getUserData())) {
                        targetView.setImage(fxImg);
                    }
                });
            } catch (Exception ignored) {
            }
        });
    }

    private final class GroupedSearchResultCell extends ListCell<GroupedSearchResult> {

        private final Label fileTypeBadge = new Label();
        private final Label titleLabel = new Label();
        private final Label relevanceBadge = new Label();
        private final Label matchCountBadge = new Label();
        private final Label pathLabel = new Label();
        private final TextFlow snippetFlow = new TextFlow();
        private final ImageView thumbnailView = new ImageView();
        private final StackPane thumbnailBox = new StackPane(thumbnailView);
        private final VBox extraMatchesBox = new VBox(8);
        private final Button toggleMatchesButton = new Button();
        private final Button openButton = new Button("Open File");
        private final Button revealButton = new Button("Reveal in Folder");
        private final VBox card;

        GroupedSearchResultCell() {
            fileTypeBadge.getStyleClass().add("file-type-badge");
            fileTypeBadge.setMinWidth(Region.USE_PREF_SIZE);
            titleLabel.getStyleClass().add("result-title");
            relevanceBadge.getStyleClass().add("relevance-badge");
            relevanceBadge.setMinWidth(Region.USE_PREF_SIZE);
            matchCountBadge.getStyleClass().add("match-count-badge");
            matchCountBadge.setMinWidth(Region.USE_PREF_SIZE);
            pathLabel.getStyleClass().add("result-path");

            snippetFlow.maxWidthProperty().bind(resultsListView.widthProperty().subtract(180));

            thumbnailView.setFitWidth(96);
            thumbnailView.setFitHeight(72);
            thumbnailView.setPreserveRatio(true);
            thumbnailView.setSmooth(true);
            Rectangle clip = new Rectangle(96, 72);
            clip.setArcWidth(8);
            clip.setArcHeight(8);
            thumbnailBox.setClip(clip);
            thumbnailBox.setPrefSize(96, 72);
            thumbnailBox.setMinSize(96, 72);
            thumbnailBox.setMaxSize(96, 72);
            thumbnailBox.getStyleClass().add("result-thumbnail-box");

            extraMatchesBox.getStyleClass().add("extra-matches-box");

            toggleMatchesButton.getStyleClass().add("link-button");
            openButton.getStyleClass().add("secondary-button");
            revealButton.getStyleClass().add("secondary-button");

            Region headerSpacer = new Region();
            HBox.setHgrow(headerSpacer, Priority.ALWAYS);
            HBox headerRow = new HBox(8, fileTypeBadge, titleLabel, headerSpacer, relevanceBadge, matchCountBadge);
            headerRow.setAlignment(Pos.CENTER_LEFT);

            HBox actionRow = new HBox(8, openButton, revealButton, toggleMatchesButton);
            actionRow.setAlignment(Pos.CENTER_LEFT);

            VBox textColumn = new VBox(5, headerRow, pathLabel, snippetFlow, extraMatchesBox, actionRow);
            HBox.setHgrow(textColumn, Priority.ALWAYS);

            HBox bodyRow = new HBox(12, thumbnailBox, textColumn);
            bodyRow.setAlignment(Pos.TOP_LEFT);

            card = new VBox(bodyRow);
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

            FileTypeBadge badge = classifyFileType(fileName);
            fileTypeBadge.setText(badge.label());
            fileTypeBadge.getStyleClass().removeAll(
                    "ftype-pdf", "ftype-doc", "ftype-ppt", "ftype-img",
                    "ftype-audio", "ftype-video", "ftype-email", "ftype-text");
            fileTypeBadge.getStyleClass().add(badge.styleClass());

            boolean fileExistsOnDisk = java.nio.file.Files.isRegularFile(filePath);
            if (badge.isImage() && fileExistsOnDisk) {
                thumbnailBox.setVisible(true);
                thumbnailBox.setManaged(true);
                thumbnailView.setUserData(filePath);
                loadThumbnailInto(filePath, thumbnailView);
            } else {
                thumbnailBox.setVisible(false);
                thumbnailBox.setManaged(false);
                thumbnailView.setUserData(null);
                thumbnailView.setImage(null);
                if (!fileExistsOnDisk) {
                    thumbnailCache.remove(filePath);
                }
            }

            titleLabel.setText(fileName);
            relevanceBadge.setText(computeRelevancePercent(best) + "% match");
            String basePath = parent != null ? parent.toString() : filePath.toString();
            String locationText = best.locationLabel() != null
                    ? basePath + "  \u2022  " + best.locationLabel()
                    : basePath;
            if (!fileExistsOnDisk) {
                locationText += "  \u2022  File moved or deleted";
            }
            pathLabel.setText(locationText);
            populateHighlightedSnippet(snippetFlow, best.snippet(), lastExecutedQuery);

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
                        TextFlow extraFlow = new TextFlow();
                        extraFlow.maxWidthProperty().bind(resultsListView.widthProperty().subtract(196));
                        populateHighlightedSnippet(extraFlow, extra.snippet(), lastExecutedQuery);
                        itemBox.getChildren().add(extraFlow);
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
