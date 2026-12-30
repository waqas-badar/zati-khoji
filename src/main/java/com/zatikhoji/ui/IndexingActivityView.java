package com.zatikhoji.ui;

import com.zatikhoji.core.ingestion.FileScanner;
import com.zatikhoji.core.search.FileIndexingEvent;
import javafx.animation.PauseTransition;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.control.Tooltip;
import javafx.scene.control.TreeCell;
import javafx.scene.control.TreeItem;
import javafx.scene.control.TreeView;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.util.Duration;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Directory-tree Indexing Activity monitor showing live scan counts, per-file progress bars,
 * page/timestamp detail, and color-coded status badges (Indexed, Unchanged, Oversized, Error).
 * Uses batched initial loading, O(depth) incremental folder counters, and coalesced refreshes
 * so whole-drive scans with tens of thousands of files stay responsive.
 */
public class IndexingActivityView extends VBox {

    private static final int AUTO_COLLAPSE_THRESHOLD = 100;

    public enum FilterMode {
        ALL,
        ACTIVE_AND_INDEXED,
        SKIPPED_AND_WARNINGS
    }

    private static final class ActivityNode {
        final Path path;
        final Path rootPath;
        final String displayName;
        final boolean directory;

        FileIndexingEvent.Status status = FileIndexingEvent.Status.QUEUED;
        double progress = 0.0;
        String detail = "";

        int totalFiles;
        int indexedFiles;
        int unchangedFiles;
        int warningFiles;

        ActivityNode(Path path, Path rootPath, String displayName, boolean directory) {
            this.path = path;
            this.rootPath = rootPath;
            this.displayName = displayName;
            this.directory = directory;
        }
    }

    private final Label summaryLabel = new Label("Click \"Index All\" to monitor file-by-file indexing progress.");
    private final ToggleGroup filterGroup = new ToggleGroup();
    private final ToggleButton allFilterBtn = new ToggleButton("All");
    private final ToggleButton activeFilterBtn = new ToggleButton("Active & Indexed");
    private final ToggleButton skippedFilterBtn = new ToggleButton("Skipped / Warnings");

    private final TreeItem<ActivityNode> hiddenRoot = new TreeItem<>(
            new ActivityNode(Path.of(""), Path.of(""), "Root", true));
    private final TreeView<ActivityNode> treeView = new TreeView<>(hiddenRoot);

    private final Map<Path, ActivityNode> allFileNodes = new LinkedHashMap<>();
    private final Map<Path, TreeItem<ActivityNode>> visibleFolderItems = new LinkedHashMap<>();
    private final Map<Path, TreeItem<ActivityNode>> visibleFileItems = new LinkedHashMap<>();
    private final List<Path> activeRoots = new ArrayList<>();

    private final PauseTransition refreshCoalescer = new PauseTransition(Duration.millis(100));
    private boolean refreshScheduled = false;

    private FilterMode currentFilter = FilterMode.ALL;
    private int totalCount;
    private int indexedCount;
    private int unchangedCount;
    private int warningCount;
    private int failedCount;

    public IndexingActivityView() {
        setSpacing(10);
        setPadding(new Insets(12, 16, 12, 16));
        getStyleClass().add("activity-pane");

        summaryLabel.getStyleClass().add("activity-summary");
        summaryLabel.setWrapText(true);

        setupFilterButton(allFilterBtn, FilterMode.ALL, true);
        setupFilterButton(activeFilterBtn, FilterMode.ACTIVE_AND_INDEXED, false);
        setupFilterButton(skippedFilterBtn, FilterMode.SKIPPED_AND_WARNINGS, false);

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);

        HBox filterBar = new HBox(6, summaryLabel, spacer, allFilterBtn, activeFilterBtn, skippedFilterBtn);
        filterBar.setAlignment(Pos.CENTER_LEFT);

        treeView.setShowRoot(false);
        treeView.getStyleClass().add("activity-tree");
        treeView.setCellFactory(tv -> new ActivityTreeCell());
        VBox.setVgrow(treeView, Priority.ALWAYS);

        refreshCoalescer.setOnFinished(e -> {
            refreshScheduled = false;
            updateSummaryText();
            treeView.refresh();
        });

        getChildren().addAll(filterBar, treeView);
    }

    public void beginSession(List<Path> roots) {
        refreshCoalescer.stop();
        refreshScheduled = false;
        allFileNodes.clear();
        visibleFolderItems.clear();
        visibleFileItems.clear();
        hiddenRoot.getChildren().clear();
        activeRoots.clear();
        totalCount = 0;
        indexedCount = 0;
        unchangedCount = 0;
        warningCount = 0;
        failedCount = 0;

        if (roots != null) {
            for (Path root : roots) {
                Path norm = root.toAbsolutePath().normalize();
                activeRoots.add(norm);
                ensureFolderItem(norm, norm, true);
            }
        }
        summaryLabel.setText("Scanning folders...");
        treeView.refresh();
    }

    public void onScanProgress(Path rootPath, FileScanner.ScanProgress progress) {
        if (progress == null) {
            return;
        }
        String rootLabel = rootPath != null && rootPath.getFileName() != null
                ? rootPath.getFileName().toString()
                : (rootPath != null ? rootPath.toString() : "");
        String currentDir = progress.currentDirectory() != null ? progress.currentDirectory().toString() : "";
        if (currentDir.length() > 60) {
            currentDir = "..." + currentDir.substring(currentDir.length() - 57);
        }
        summaryLabel.setText(String.format(
                "Scanning %s \u2014 %,d folders checked, %,d files found (%s)",
                rootLabel, progress.directoriesVisited(), progress.filesFound(), currentDir));
    }

    /**
     * Populates all initially discovered files for a root in a single O(N * depth) pass
     * and refreshes the TreeView once (avoiding N separate UI updates on large drives).
     */
    public void onFilesDiscovered(List<FileIndexingEvent> initialEvents) {
        if (initialEvents == null || initialEvents.isEmpty()) {
            updateSummaryText();
            treeView.refresh();
            return;
        }

        boolean expandSubfolders = (totalCount + initialEvents.size()) <= AUTO_COLLAPSE_THRESHOLD;

        for (FileIndexingEvent event : initialEvents) {
            Path root = event.rootPath().toAbsolutePath().normalize();
            Path file = event.filePath().toAbsolutePath().normalize();

            ActivityNode node = allFileNodes.get(file);
            FileIndexingEvent.Status prevStatus = null;
            boolean isNew = (node == null);
            if (isNew) {
                String name = file.getFileName() != null ? file.getFileName().toString() : file.toString();
                node = new ActivityNode(file, root, name, false);
                allFileNodes.put(file, node);
                totalCount++;
            } else {
                prevStatus = node.status;
            }

            updateAggregateCounters(prevStatus, event.status());
            node.status = event.status();
            node.progress = event.progress();
            node.detail = event.detail() != null ? event.detail() : "";

            if (matchesFilter(node, currentFilter) && !visibleFileItems.containsKey(file)) {
                insertFileIntoVisibleTree(node, expandSubfolders);
            }
            adjustAncestorFolderCounts(node, isNew, prevStatus, event.status());
        }

        updateSummaryText();
        treeView.refresh();
    }

    public void onFileEvent(FileIndexingEvent event) {
        if (event == null) {
            return;
        }
        Path root = event.rootPath().toAbsolutePath().normalize();
        Path file = event.filePath().toAbsolutePath().normalize();

        ActivityNode node = allFileNodes.get(file);
        FileIndexingEvent.Status prevStatus = null;
        boolean isNew = (node == null);
        if (isNew) {
            String name = file.getFileName() != null ? file.getFileName().toString() : file.toString();
            node = new ActivityNode(file, root, name, false);
            allFileNodes.put(file, node);
            totalCount++;
        } else {
            prevStatus = node.status;
        }

        updateAggregateCounters(prevStatus, event.status());
        node.status = event.status();
        node.progress = event.progress();
        node.detail = event.detail() != null ? event.detail() : "";

        boolean shouldShow = matchesFilter(node, currentFilter);
        TreeItem<ActivityNode> existingItem = visibleFileItems.get(file);
        if (shouldShow) {
            if (existingItem == null) {
                boolean expandSubfolders = totalCount <= AUTO_COLLAPSE_THRESHOLD;
                insertFileIntoVisibleTree(node, expandSubfolders);
            }
            if (event.status() == FileIndexingEvent.Status.INDEXING) {
                expandAncestors(node);
            }
        } else if (existingItem != null) {
            removeFileFromVisibleTree(file);
        }

        adjustAncestorFolderCounts(node, isNew, prevStatus, event.status());
        scheduleRefresh();
    }

    private void scheduleRefresh() {
        if (!refreshScheduled) {
            refreshScheduled = true;
            refreshCoalescer.playFromStart();
        }
    }

    private void setupFilterButton(ToggleButton button, FilterMode mode, boolean selected) {
        button.setToggleGroup(filterGroup);
        button.setSelected(selected);
        button.getStyleClass().add("filter-chip");
        button.setOnAction(e -> {
            if (!button.isSelected()) {
                button.setSelected(true);
                return;
            }
            if (currentFilter != mode) {
                currentFilter = mode;
                rebuildVisibleTree();
            }
        });
    }

    private void rebuildVisibleTree() {
        visibleFolderItems.clear();
        visibleFileItems.clear();
        hiddenRoot.getChildren().clear();

        boolean expandSubfolders = totalCount <= AUTO_COLLAPSE_THRESHOLD;
        if (currentFilter == FilterMode.ALL) {
            for (Path root : activeRoots) {
                ensureFolderItem(root, root, true);
            }
        }
        for (ActivityNode node : allFileNodes.values()) {
            if (matchesFilter(node, currentFilter)) {
                insertFileIntoVisibleTree(node, expandSubfolders);
            }
        }
        recomputeAllVisibleFolderCounts();
        updateSummaryText();
        treeView.refresh();
    }

    private void insertFileIntoVisibleTree(ActivityNode fileNode, boolean expandSubfolders) {
        Path parentDir = fileNode.path.getParent();
        if (parentDir == null || !parentDir.startsWith(fileNode.rootPath)) {
            parentDir = fileNode.rootPath;
        }
        TreeItem<ActivityNode> parentItem = ensureFolderItem(fileNode.rootPath, parentDir, expandSubfolders);
        TreeItem<ActivityNode> fileItem = new TreeItem<>(fileNode);
        parentItem.getChildren().add(fileItem);
        visibleFileItems.put(fileNode.path, fileItem);
    }

    private void expandAncestors(ActivityNode fileNode) {
        Path dir = fileNode.path.getParent();
        if (dir == null || !dir.startsWith(fileNode.rootPath)) {
            dir = fileNode.rootPath;
        }
        while (dir != null && dir.startsWith(fileNode.rootPath)) {
            TreeItem<ActivityNode> folderItem = visibleFolderItems.get(dir);
            if (folderItem != null && !folderItem.isExpanded()) {
                folderItem.setExpanded(true);
            }
            if (dir.equals(fileNode.rootPath)) {
                break;
            }
            dir = dir.getParent();
        }
    }

    private void removeFileFromVisibleTree(Path filePath) {
        TreeItem<ActivityNode> item = visibleFileItems.remove(filePath);
        if (item == null) {
            return;
        }
        TreeItem<ActivityNode> parent = item.getParent();
        if (parent != null) {
            parent.getChildren().remove(item);
            while (parent != null && parent != hiddenRoot && parent.getChildren().isEmpty()
                    && currentFilter != FilterMode.ALL) {
                TreeItem<ActivityNode> grandParent = parent.getParent();
                visibleFolderItems.remove(parent.getValue().path);
                if (grandParent != null) {
                    grandParent.getChildren().remove(parent);
                }
                parent = grandParent;
            }
        }
    }

    private TreeItem<ActivityNode> ensureFolderItem(Path rootPath, Path folderPath, boolean expandSubfolders) {
        TreeItem<ActivityNode> existing = visibleFolderItems.get(folderPath);
        if (existing != null) {
            return existing;
        }

        boolean isRoot = folderPath.equals(rootPath) || folderPath.getParent() == null || !folderPath.startsWith(rootPath);
        TreeItem<ActivityNode> parentItem = isRoot
                ? hiddenRoot
                : ensureFolderItem(rootPath, folderPath.getParent(), expandSubfolders);

        String label = folderPath.getFileName() != null
                ? folderPath.getFileName().toString()
                : folderPath.toString();
        ActivityNode folderNode = new ActivityNode(folderPath, rootPath, label, true);
        TreeItem<ActivityNode> folderItem = new TreeItem<>(folderNode);
        folderItem.setExpanded(isRoot || expandSubfolders);

        int insertIdx = 0;
        for (TreeItem<ActivityNode> child : parentItem.getChildren()) {
            if (child.getValue().directory) {
                insertIdx++;
            } else {
                break;
            }
        }
        parentItem.getChildren().add(insertIdx, folderItem);
        visibleFolderItems.put(folderPath, folderItem);
        return folderItem;
    }

    /**
     * O(depth) incremental update of ancestor folder counters for a single file transition.
     */
    private void adjustAncestorFolderCounts(
            ActivityNode fileNode,
            boolean isNew,
            FileIndexingEvent.Status prev,
            FileIndexingEvent.Status next
    ) {
        if (!isNew && prev == next) {
            return;
        }
        Path dir = fileNode.path.getParent();
        if (dir == null || !dir.startsWith(fileNode.rootPath)) {
            dir = fileNode.rootPath;
        }
        while (dir != null && dir.startsWith(fileNode.rootPath)) {
            TreeItem<ActivityNode> folderItem = visibleFolderItems.get(dir);
            if (folderItem != null) {
                ActivityNode fn = folderItem.getValue();
                if (isNew) {
                    fn.totalFiles++;
                }
                if (prev != null) {
                    switch (prev) {
                        case INDEXED -> fn.indexedFiles--;
                        case SKIPPED_UNCHANGED -> fn.unchangedFiles--;
                        case SKIPPED_OVERSIZED, SKIPPED_EMPTY, FAILED -> fn.warningFiles--;
                        default -> {
                        }
                    }
                }
                switch (next) {
                    case INDEXED -> fn.indexedFiles++;
                    case SKIPPED_UNCHANGED -> fn.unchangedFiles++;
                    case SKIPPED_OVERSIZED, SKIPPED_EMPTY, FAILED -> fn.warningFiles++;
                    default -> {
                    }
                }
            }
            if (dir.equals(fileNode.rootPath)) {
                break;
            }
            dir = dir.getParent();
        }
    }

    private void recomputeAllVisibleFolderCounts() {
        for (TreeItem<ActivityNode> folderItem : visibleFolderItems.values()) {
            ActivityNode fn = folderItem.getValue();
            fn.totalFiles = 0;
            fn.indexedFiles = 0;
            fn.unchangedFiles = 0;
            fn.warningFiles = 0;
        }
        for (ActivityNode fileNode : allFileNodes.values()) {
            adjustAncestorFolderCounts(fileNode, true, null, fileNode.status);
        }
    }

    private void updateAggregateCounters(FileIndexingEvent.Status prev, FileIndexingEvent.Status next) {
        if (prev == next) {
            return;
        }
        if (prev != null) {
            switch (prev) {
                case INDEXED -> indexedCount--;
                case SKIPPED_UNCHANGED -> unchangedCount--;
                case SKIPPED_OVERSIZED, SKIPPED_EMPTY -> warningCount--;
                case FAILED -> failedCount--;
                default -> {
                }
            }
        }
        switch (next) {
            case INDEXED -> indexedCount++;
            case SKIPPED_UNCHANGED -> unchangedCount++;
            case SKIPPED_OVERSIZED, SKIPPED_EMPTY -> warningCount++;
            case FAILED -> failedCount++;
            default -> {
            }
        }
    }

    private void updateSummaryText() {
        int remaining = Math.max(0, totalCount - indexedCount - unchangedCount - warningCount - failedCount);
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%,d %s", totalCount, totalCount == 1 ? "file" : "files"));
        sb.append(String.format("  \u2022  %,d indexed", indexedCount));
        sb.append(String.format("  \u2022  %,d unchanged", unchangedCount));
        if (warningCount > 0) {
            sb.append(String.format("  \u2022  %,d skipped", warningCount));
        }
        if (failedCount > 0) {
            sb.append(String.format("  \u2022  %,d failed", failedCount));
        }
        if (remaining > 0) {
            sb.append(String.format("  \u2022  %,d remaining", remaining));
        }
        summaryLabel.setText(sb.toString());
    }

    private static boolean matchesFilter(ActivityNode node, FilterMode mode) {
        return switch (mode) {
            case ALL -> true;
            case ACTIVE_AND_INDEXED -> node.status == FileIndexingEvent.Status.CHECKING
                    || node.status == FileIndexingEvent.Status.INDEXING
                    || node.status == FileIndexingEvent.Status.INDEXED;
            case SKIPPED_AND_WARNINGS -> node.status == FileIndexingEvent.Status.SKIPPED_UNCHANGED
                    || node.status == FileIndexingEvent.Status.SKIPPED_OVERSIZED
                    || node.status == FileIndexingEvent.Status.SKIPPED_EMPTY
                    || node.status == FileIndexingEvent.Status.FAILED;
        };
    }

    private static final class ActivityTreeCell extends TreeCell<ActivityNode> {

        private final Label nameLabel = new Label();
        private final Label detailLabel = new Label();
        private final ProgressBar fileBar = new ProgressBar(0);
        private final Label badgeLabel = new Label();
        private final HBox row;

        ActivityTreeCell() {
            nameLabel.getStyleClass().add("activity-file-name");
            detailLabel.getStyleClass().add("activity-file-detail");
            fileBar.setPrefWidth(110);
            fileBar.setMinWidth(90);
            fileBar.setMaxHeight(10);
            fileBar.getStyleClass().add("root-progress-bar");
            badgeLabel.getStyleClass().add("activity-badge");

            Region spacer = new Region();
            HBox.setHgrow(spacer, Priority.ALWAYS);

            row = new HBox(10, nameLabel, spacer, detailLabel, fileBar, badgeLabel);
            row.setAlignment(Pos.CENTER_LEFT);
            row.setPadding(new Insets(3, 6, 3, 2));
        }

        @Override
        protected void updateItem(ActivityNode node, boolean empty) {
            super.updateItem(node, empty);
            if (empty || node == null) {
                setGraphic(null);
                setTooltip(null);
                return;
            }

            if (node.directory) {
                nameLabel.setText("\uD83D\uDCC1 " + node.displayName);
                nameLabel.getStyleClass().removeAll("activity-file-name");
                if (!nameLabel.getStyleClass().contains("activity-folder-name")) {
                    nameLabel.getStyleClass().add("activity-folder-name");
                }
                fileBar.setVisible(false);
                fileBar.setManaged(false);
                badgeLabel.setVisible(false);
                badgeLabel.setManaged(false);

                if (node.totalFiles > 0) {
                    StringBuilder summary = new StringBuilder();
                    summary.append(node.indexedFiles).append(" indexed");
                    if (node.unchangedFiles > 0) {
                        summary.append(", ").append(node.unchangedFiles).append(" unchanged");
                    }
                    if (node.warningFiles > 0) {
                        summary.append(", ").append(node.warningFiles).append(" skipped");
                    }
                    detailLabel.setText(summary.toString());
                    detailLabel.setVisible(true);
                    detailLabel.setManaged(true);
                } else {
                    detailLabel.setVisible(false);
                    detailLabel.setManaged(false);
                }
                setTooltip(new Tooltip(node.path.toString()));
                setGraphic(row);
                return;
            }

            nameLabel.setText(node.displayName);
            nameLabel.getStyleClass().removeAll("activity-folder-name");
            if (!nameLabel.getStyleClass().contains("activity-file-name")) {
                nameLabel.getStyleClass().add("activity-file-name");
            }

            boolean showBar = node.status == FileIndexingEvent.Status.INDEXING
                    || node.status == FileIndexingEvent.Status.CHECKING;
            fileBar.setVisible(showBar);
            fileBar.setManaged(showBar);
            if (showBar) {
                fileBar.setProgress(node.progress >= 0 ? node.progress : ProgressBar.INDETERMINATE_PROGRESS);
            }

            boolean showDetail = node.detail != null && !node.detail.isBlank()
                    && node.status != FileIndexingEvent.Status.QUEUED
                    && node.status != FileIndexingEvent.Status.SKIPPED_UNCHANGED;
            detailLabel.setText(showDetail ? node.detail : "");
            detailLabel.setVisible(showDetail);
            detailLabel.setManaged(showDetail);

            badgeLabel.setVisible(true);
            badgeLabel.setManaged(true);
            badgeLabel.getStyleClass().removeAll(
                    "badge-queued", "badge-active", "badge-ok", "badge-muted", "badge-warn", "badge-error");

            switch (node.status) {
                case QUEUED -> {
                    badgeLabel.setText("Queued");
                    badgeLabel.getStyleClass().add("badge-queued");
                }
                case CHECKING -> {
                    badgeLabel.setText("Checking");
                    badgeLabel.getStyleClass().add("badge-active");
                }
                case INDEXING -> {
                    badgeLabel.setText(node.progress >= 0
                            ? (int) Math.round(node.progress * 100.0) + "%"
                            : "Indexing");
                    badgeLabel.getStyleClass().add("badge-active");
                }
                case INDEXED -> {
                    badgeLabel.setText("\u2713 Indexed");
                    badgeLabel.getStyleClass().add("badge-ok");
                }
                case SKIPPED_UNCHANGED -> {
                    badgeLabel.setText("Unchanged");
                    badgeLabel.getStyleClass().add("badge-muted");
                }
                case SKIPPED_OVERSIZED -> {
                    badgeLabel.setText("Oversized");
                    badgeLabel.getStyleClass().add("badge-warn");
                }
                case SKIPPED_EMPTY -> {
                    badgeLabel.setText("Empty");
                    badgeLabel.getStyleClass().add("badge-muted");
                }
                case FAILED -> {
                    badgeLabel.setText("Error");
                    badgeLabel.getStyleClass().add("badge-error");
                }
            }

            String tip = node.path.toString();
            if (node.detail != null && !node.detail.isBlank()) {
                tip += "\n" + node.detail;
            }
            setTooltip(new Tooltip(tip));
            setGraphic(row);
        }
    }
}
