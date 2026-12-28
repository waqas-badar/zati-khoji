package com.zatikhoji.core.embedding;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.time.Duration;
import java.util.Objects;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Thread-safe lazy-loading and idle-offloading guard for native ONNX sessions (text, vision, audio).
 * Guarantees that a session is never closed while an inference is in flight, and automatically
 * releases native memory back to the OS after the configured idle timeout.
 */
public class ManagedOnnxSession<T extends AutoCloseable> implements AutoCloseable {

    private static final Logger LOGGER = LoggerFactory.getLogger(ManagedOnnxSession.class);

    @FunctionalInterface
    public interface SessionLoader<T> {
        T load() throws Exception;
    }

    @FunctionalInterface
    public interface SessionTask<T, R> {
        R run(T session) throws Exception;
    }

    private final String name;
    private final SessionLoader<T> loader;
    private final Duration idleTimeout;
    private final Runnable onWakeCallback;
    private final ScheduledExecutorService scheduler;
    private final ReentrantLock lock = new ReentrantLock();

    private T session;
    private int activeInferences;
    private ScheduledFuture<?> pendingUnload;
    private boolean closed;

    public ManagedOnnxSession(
            String name,
            SessionLoader<T> loader,
            Duration idleTimeout,
            Runnable onWakeCallback
    ) {
        this.name = Objects.requireNonNull(name, "name must not be null");
        this.loader = Objects.requireNonNull(loader, "loader must not be null");
        this.idleTimeout = idleTimeout;
        this.onWakeCallback = onWakeCallback;
        this.scheduler = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "zati-khoji-onnx-idle-" + name);
            t.setDaemon(true);
            return t;
        });
    }

    /**
     * Executes {@code task} using the managed session, lazily loading it if offloaded,
     * and guarding it against idle eviction until the task completes.
     */
    public <R> R execute(SessionTask<T, R> task) throws Exception {
        Objects.requireNonNull(task, "task must not be null");

        T currentSession;
        lock.lock();
        try {
            if (closed) {
                throw new IllegalStateException("ManagedOnnxSession '" + name + "' is closed");
            }
            cancelPendingUnloadLocked();
            if (session == null) {
                if (onWakeCallback != null) {
                    onWakeCallback.run();
                }
                LOGGER.info("Loading ONNX session '{}'...", name);
                session = Objects.requireNonNull(loader.load(), "SessionLoader returned null for '" + name + "'");
            }
            activeInferences++;
            currentSession = session;
        } finally {
            lock.unlock();
        }

        try {
            return task.run(currentSession);
        } finally {
            lock.lock();
            try {
                activeInferences--;
                if (activeInferences == 0 && !closed && idleTimeout != null && !idleTimeout.isZero() && !idleTimeout.isNegative()) {
                    scheduleUnloadLocked();
                }
            } finally {
                lock.unlock();
            }
        }
    }

    public boolean isLoaded() {
        lock.lock();
        try {
            return session != null;
        } finally {
            lock.unlock();
        }
    }

    public int activeInferences() {
        lock.lock();
        try {
            return activeInferences;
        } finally {
            lock.unlock();
        }
    }

    /**
     * Unloads the session immediately if no inference is currently active.
     */
    public void unloadIfIdle() {
        T toClose = null;
        lock.lock();
        try {
            if (activeInferences > 0 || session == null) {
                return;
            }
            cancelPendingUnloadLocked();
            toClose = session;
            session = null;
        } finally {
            lock.unlock();
        }

        if (toClose != null) {
            closeQuietly(toClose);
            LOGGER.info("Offloaded idle ONNX session '{}' to free native memory", name);
        }
    }

    @Override
    public void close() {
        T toClose = null;
        lock.lock();
        try {
            if (closed) {
                return;
            }
            closed = true;
            cancelPendingUnloadLocked();
            toClose = session;
            session = null;
        } finally {
            lock.unlock();
        }

        scheduler.shutdownNow();
        if (toClose != null) {
            closeQuietly(toClose);
            LOGGER.info("Closed ONNX session '{}'", name);
        }
    }

    private void scheduleUnloadLocked() {
        cancelPendingUnloadLocked();
        long delayMs = Math.max(1L, idleTimeout.toMillis());
        pendingUnload = scheduler.schedule(this::unloadIfIdle, delayMs, TimeUnit.MILLISECONDS);
    }

    private void cancelPendingUnloadLocked() {
        if (pendingUnload != null) {
            pendingUnload.cancel(false);
            pendingUnload = null;
        }
    }

    private void closeQuietly(T resource) {
        try {
            resource.close();
        } catch (Exception e) {
            LOGGER.warn("Error closing ONNX session '{}': {}", name, e.getMessage());
        }
    }
}
