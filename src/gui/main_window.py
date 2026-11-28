"""Main GUI window for AssetList application."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QThread, Signal, Slot, QSize, QUrl
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QIcon, QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QProgressBar, QTextEdit, QFileDialog,
    QComboBox, QCheckBox, QGroupBox, QFormLayout, QLineEdit,
    QMessageBox, QSplitter, QTreeWidget, QTreeWidgetItem,
    QHeaderView, QTabWidget, QScrollArea, QFrame, QSizePolicy,
    QStyle, QDialog, QDialogButtonBox, QSpinBox, QDoubleSpinBox
)

from ..core.models import (
    AnalysisConfig, LLMEngine, WhisperModel, Asset, AssetStatus, Priority, AssetType, AssetRole
)
from ..core.pipeline import AssetListPipeline, create_pipeline

if TYPE_CHECKING:
    from ..core.models import AssetListProject

logger = logging.getLogger(__name__)


class DropZone(QFrame):
    """Drag-and-drop zone for audio/video files."""

    file_dropped = Signal(Path)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(400, 200)
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Sunken)
        self.setStyleSheet("""
            DropZone {
                border: 2px dashed #888;
                border-radius: 12px;
                background-color: #fafafa;
            }
            DropZone[dragActive="true"] {
                border-color: #0078d4;
                background-color: #e6f2ff;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        icon_label = QLabel()
        icon_label.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay).pixmap(64, 64))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.text_label = QLabel("Trascina qui il tuo file audio/video\n\noppure clicca per selezionare")
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_label.setWordWrap(True)
        font = QFont()
        font.setPointSize(12)
        self.text_label.setFont(font)

        layout.addWidget(icon_label)
        layout.addWidget(self.text_label)

        self.file_path: Path | None = None
        self._drag_active = False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and self._is_valid_media(urls[0].toLocalFile()):
                event.acceptProposedAction()
                self._drag_active = True
                self.setProperty("dragActive", True)
                self.style().unpolish(self)
                self.style().polish(self)

    def dragLeaveEvent(self, event) -> None:
        self._drag_active = False
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_active = False
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)

        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                path = Path(url.toLocalFile())
                if self._is_valid_media(str(path)):
                    self.set_file(path)
                    self.file_dropped.emit(path)
                    break

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.browse_file()

    def _is_valid_media(self, path: str) -> bool:
        ext = Path(path).suffix.lower()
        valid = {
            ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg",
            ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac",
        }
        return ext in valid

    def set_file(self, path: Path) -> None:
        self.file_path = path
        self.text_label.setText(f"📁 {path.name}\n({path.stat().st_size / 1e6:.1f} MB)")
        self.setToolTip(str(path))

    def browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleziona file audio/video",
            "", "Media Files (*.mp4 *.mov *.mkv *.webm *.avi *.wav *.mp3 *.m4a *.flac *.ogg *.opus)"
        )
        if path:
            self.set_file(Path(path))
            self.file_dropped.emit(Path(path))


class SettingsDialog(QDialog):
    """Settings dialog for pipeline configuration."""

    def __init__(self, config: AnalysisConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Impostazioni Analisi")
        self.setModal(True)
        self.resize(500, 600)
        self.config = config
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        # Transcription tab
        trans_tab = QWidget()
        trans_layout = QFormLayout(trans_tab)

        self.whisper_model = QComboBox()
        self.whisper_model.addItems([m.value for m in WhisperModel])
        self.whisper_model.setCurrentText(self.config.whisper_model.value)
        trans_layout.addRow("Modello Whisper:", self.whisper_model)

        self.language = QComboBox()
        self.language.addItems(["auto", "it", "en", "es", "fr", "de", "pt", "zh", "ja", "ko"])
        self.language.setCurrentText(self.config.language or "auto")
        self.language.setEditable(True)
        trans_layout.addRow("Lingua:", self.language)

        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        self.device.setCurrentText(self.config.device)
        trans_layout.addRow("Device:", self.device)

        self.compute_type = QComboBox()
        self.compute_type.addItems(["auto", "int8", "float16", "float32"])
        self.compute_type.setCurrentText(self.config.compute_type)
        trans_layout.addRow("Compute Type:", self.compute_type)

        tabs.addTab(trans_tab, "🎙️ Trascrizione")

        # LLM tab
        llm_tab = QWidget()
        llm_layout = QFormLayout(llm_tab)

        self.llm_engine = QComboBox()
        self.llm_engine.addItems([e.value for e in LLMEngine])
        self.llm_engine.setCurrentText(self.config.llm_engine.value)
        self.llm_engine.currentTextChanged.connect(self._on_engine_change)
        llm_layout.addRow("Motore LLM:", self.llm_engine)

        self.ollama_model = QLineEdit(self.config.ollama_model)
        llm_layout.addRow("Modello Ollama:", self.ollama_model)

        self.ollama_host = QLineEdit(self.config.ollama_host)
        llm_layout.addRow("Host Ollama:", self.ollama_host)

        self.openai_key = QLineEdit(self.config.openai_api_key or "")
        self.openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        llm_layout.addRow("OpenAI API Key:", self.openai_key)

        self.openai_model = QLineEdit(self.config.openai_model)
        llm_layout.addRow("Modello OpenAI:", self.openai_model)

        self.anthropic_key = QLineEdit(self.config.anthropic_api_key or "")
        self.anthropic_key.setEchoMode(QLineEdit.EchoMode.Password)
        llm_layout.addRow("Anthropic API Key:", self.anthropic_key)

        self.anthropic_model = QLineEdit(self.config.anthropic_model)
        llm_layout.addRow("Modello Anthropic:", self.anthropic_model)

        tabs.addTab(llm_tab, "🤖 LLM Analysis")

        # Output tab
        out_tab = QWidget()
        out_layout = QFormLayout(out_tab)

        self.project_name = QLineEdit(self.config.project_name or "")
        out_layout.addRow("Nome Progetto:", self.project_name)

        self.output_dir = QLineEdit(str(self.config.output_dir))
        out_layout.addRow("Cartella Output:", self.output_dir)

        self.gen_json = QCheckBox("Genera JSON")
        self.gen_json.setChecked(self.config.generate_json)
        out_layout.addRow(self.gen_json)

        self.gen_md = QCheckBox("Genera Markdown")
        self.gen_md.setChecked(self.config.generate_markdown)
        out_layout.addRow(self.gen_md)

        self.gen_csv = QCheckBox("Genera CSV")
        self.gen_csv.setChecked(self.config.generate_csv)
        out_layout.addRow(self.gen_csv)

        self.auto_sync = QCheckBox("Sincronizza automaticamente con media/index.json")
        self.auto_sync.setChecked(self.config.auto_sync)
        out_layout.addRow(self.auto_sync)

        self.media_index_path = QLineEdit(str(self.config.media_index_path) if self.config.media_index_path else "")
        out_layout.addRow("Percorso media/index.json:", self.media_index_path)

        tabs.addTab(out_tab, "📁 Output")

        layout.addWidget(tabs)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._on_engine_change(self.llm_engine.currentText())

    def _on_engine_change(self, engine: str):
        is_ollama = engine == "ollama"
        is_openai = engine == "openai"
        is_anthropic = engine == "anthropic"

        self.ollama_model.setEnabled(is_ollama)
        self.ollama_host.setEnabled(is_ollama)
        self.openai_key.setEnabled(is_openai)
        self.openai_model.setEnabled(is_openai)
        self.anthropic_key.setEnabled(is_anthropic)
        self.anthropic_model.setEnabled(is_anthropic)

    def _accept(self):
        self.config.whisper_model = WhisperModel(self.whisper_model.currentText())
        self.config.language = self.language.currentText() if self.language.currentText() != "auto" else None
        self.config.device = self.device.currentText()
        self.config.compute_type = self.compute_type.currentText()

        self.config.llm_engine = LLMEngine(self.llm_engine.currentText())
        self.config.ollama_model = self.ollama_model.text()
        self.config.ollama_host = self.ollama_host.text()
        self.config.openai_api_key = self.openai_key.text() or None
        self.config.openai_model = self.openai_model.text()
        self.config.anthropic_api_key = self.anthropic_key.text() or None
        self.config.anthropic_model = self.anthropic_model.text()

        self.config.project_name = self.project_name.text() or None
        self.config.output_dir = Path(self.output_dir.text())
        self.config.generate_json = self.gen_json.isChecked()
        self.config.generate_markdown = self.gen_md.isChecked()
        self.config.generate_csv = self.gen_csv.isChecked()
        self.config.auto_sync = self.auto_sync.isChecked()
        self.config.media_index_path = Path(self.media_index_path.text()) if self.media_index_path.text() else None

        self.accept()


class AssetTreeWidget(QTreeWidget):
    """Tree widget for displaying assets with filtering."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(["✅", "ID", "Tipo", "Ruolo", "Priorità", "Stato", "Descrizione", "Parole chiave", "Durata", "Fonti", "Note"])
        self.setAlternatingRowColors(True)
        self.setRootIsDecorated(False)
        self.setSortingEnabled(True)
        self.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)

        header = self.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, 40)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(1, 100)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(2, 80)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(3, 80)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(4, 80)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(5, 80)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(7, 150)
        header.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(8, 70)
        header.setSectionResizeMode(9, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(9, 150)
        header.setSectionResizeMode(10, QHeaderView.ResizeMode.Stretch)

    def populate(self, assets: list[Asset]):
        self.clear()
        for asset in assets:
            item = QTreeWidgetItem()
            item.setText(0, "☑️" if asset.status == AssetStatus.HAVE else "☐")
            item.setText(1, asset.id)
            item.setText(2, asset.type.value)
            item.setText(3, asset.role.value)
            item.setText(4, asset.priority.value)
            status_text = {
                AssetStatus.HAVE: "✅ Hai",
                AssetStatus.NEED: "🔴 Serve",
                AssetStatus.MISSING_DESC: "❓ Desc?",
                AssetStatus.OPTIONAL: "⭐ Opz.",
            }.get(asset.status, "?")
            item.setText(5, status_text)
            item.setText(6, asset.description)
            item.setText(7, ", ".join(asset.keywords[:5]))
            item.setText(8, f"{asset.duration_est:.1f}s")
            item.setText(9, ", ".join(asset.suggested_sources[:3]))
            item.setText(10, asset.notes)

            # Color by status
            if asset.status == AssetStatus.HAVE:
                for col in range(11):
                    item.setBackground(col, Qt.GlobalColor.green)
            elif asset.status == AssetStatus.NEED:
                for col in range(11):
                    item.setBackground(col, Qt.GlobalColor.red)
            elif asset.status == AssetStatus.MISSING_DESC:
                for col in range(11):
                    item.setBackground(col, Qt.GlobalColor.yellow)

            item.setData(1, Qt.ItemDataRole.UserRole, asset)
            self.addTopLevelItem(item)

    def filter_assets(self, type_filter: str = "", status_filter: str = "", search_text: str = ""):
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            asset: Asset = item.data(1, Qt.ItemDataRole.UserRole)
            show = True

            if type_filter and asset.type.value != type_filter:
                show = False
            if status_filter and asset.status.value != status_filter:
                show = False
            if search_text:
                text = f"{asset.description} {' '.join(asset.keywords)} {asset.notes}".lower()
                if search_text.lower() not in text:
                    show = False

            item.setHidden(not show)


class WorkerThread(QThread):
    """Background thread for running the pipeline."""

    progress = Signal(str, float)
    finished = Signal(object)  # AssetListProject
    error = Signal(str)

    def __init__(self, pipeline: AssetListPipeline):
        super().__init__()
        self.pipeline = pipeline

    def run(self):
        try:
            def callback(msg: str, pct: float):
                self.progress.emit(msg, pct)

            project = self.pipeline.run()
            self.finished.emit(project)
        except Exception as e:
            logger.exception("Pipeline failed")
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AssetList - Lista della Spesa per Video")
        self.resize(1200, 800)
        self.config = AnalysisConfig(source_path=Path("."))
        self.project: AssetListProject | None = None
        self.worker: WorkerThread | None = None
        self._setup_ui()
        self._setup_menu()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Top bar with drop zone and controls
        top_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Drop zone + controls
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self._on_file_dropped)
        left_layout.addWidget(self.drop_zone)

        # Controls
        controls_group = QGroupBox("Controlli")
        controls_layout = QHBoxLayout(controls_group)

        self.analyze_btn = QPushButton("🔍 Analizza e Genera Lista")
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.clicked.connect(self._start_analysis)
        self.analyze_btn.setMinimumHeight(40)
        controls_layout.addWidget(self.analyze_btn)

        self.settings_btn = QPushButton("⚙️ Impostazioni")
        self.settings_btn.clicked.connect(self._show_settings)
        controls_layout.addWidget(self.settings_btn)

        self.open_output_btn = QPushButton("📂 Apri Cartella Output")
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self._open_output_folder)
        controls_layout.addWidget(self.open_output_btn)

        left_layout.addWidget(controls_group)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        left_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Pronto. Trascina un file audio/video per iniziare.")
        self.status_label.setWordWrap(True)
        left_layout.addWidget(self.status_label)

        left_widget.setMaximumWidth(450)
        top_splitter.addWidget(left_widget)

        # Right: Results tabs
        self.tabs = QTabWidget()

        # Assets tab
        assets_widget = QWidget()
        assets_layout = QVBoxLayout(assets_widget)

        # Filter bar
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filtro tipo:"))
        self.type_filter = QComboBox()
        self.type_filter.addItem("Tutti", "")
        self.type_filter.addItems([t.value for t in AssetType])
        self.type_filter.currentTextChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.type_filter)

        filter_layout.addWidget(QLabel("Stato:"))
        self.status_filter = QComboBox()
        self.status_filter.addItem("Tutti", "")
        self.status_filter.addItems([s.value for s in AssetStatus])
        self.status_filter.currentTextChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.status_filter)

        filter_layout.addWidget(QLabel("Cerca:"))
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Cerca in descrizione, parole chiave, note...")
        self.search_box.textChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.search_box)

        self.show_missing_only = QCheckBox("Solo mancanti")
        self.show_missing_only.toggled.connect(self._apply_filters)
        filter_layout.addWidget(self.show_missing_only)

        filter_layout.addStretch()
        assets_layout.addLayout(filter_layout)

        self.asset_tree = AssetTreeWidget()
        assets_layout.addWidget(self.asset_tree)

        # Summary labels
        self.summary_label = QLabel("")
        self.summary_label.setStyleSheet("font-weight: bold; padding: 5px;")
        assets_layout.addWidget(self.summary_label)

        self.tabs.addTab(assets_widget, "📋 Lista Asset")

        # Markdown tab
        self.md_view = QTextEdit()
        self.md_view.setReadOnly(True)
        self.md_view.setFont(QFont("Monospace", 10))
        self.tabs.addTab(self.md_view, "📝 Markdown")

        # Log tab
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Monospace", 9))
        self.tabs.addTab(self.log_view, "📜 Log")

        top_splitter.addWidget(self.tabs)
        top_splitter.setSizes([450, 750])

        layout.addWidget(top_splitter)

    def _setup_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        open_action = QAction("Apri file...", self)
        open_action.triggered.connect(self.drop_zone.browse_file)
        file_menu.addAction(open_action)

        file_menu.addSeparator()
        exit_action = QAction("Esci", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = menubar.addMenu("Strumenti")
        settings_action = QAction("Impostazioni...", self)
        settings_action.triggered.connect(self._show_settings)
        tools_menu.addAction(settings_action)

        scan_media_action = QAction("Scansiona cartella media...", self)
        scan_media_action.triggered.connect(self._scan_media_folder)
        tools_menu.addAction(scan_media_action)

        help_menu = menubar.addMenu("Aiuto")
        about_action = QAction("Informazioni", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    @Slot(Path)
    def _on_file_dropped(self, path: Path):
        self.config.source_path = path
        self.analyze_btn.setEnabled(True)
        self.status_label.setText(f"File selezionato: {path.name}\nClicca 'Analizza' per generare la lista asset.")
        self.tabs.setCurrentIndex(0)

    def _start_analysis(self):
        if not self.config.source_path or not self.config.source_path.exists():
            QMessageBox.warning(self, "Errore", "Seleziona prima un file audio/video valido.")
            return

        # Disable UI during analysis
        self.analyze_btn.setEnabled(False)
        self.drop_zone.setEnabled(False)
        self.settings_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Avvio analisi...")
        self.log_view.clear()

        # Create pipeline
        self.pipeline = create_pipeline(
            source_path=self.config.source_path,
            output_dir=self.config.output_dir,
            project_name=self.config.project_name,
            whisper_model=self.config.whisper_model,
            language=self.config.language,
            llm_engine=self.config.llm_engine,
            ollama_model=self.config.ollama_model,
            ollama_host=self.config.ollama_host,
            openai_api_key=self.config.openai_api_key,
            anthropic_api_key=self.config.anthropic_api_key,
            media_index_path=self.config.media_index_path,
            auto_sync=self.config.auto_sync,
            progress_callback=self._on_progress,
        )

        # Start worker thread
        self.worker = WorkerThread(self.pipeline)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    @Slot(str, float)
    def _on_progress(self, message: str, progress: float):
        self.progress_bar.setValue(int(progress * 100))
        self.progress_bar.setFormat(f"{message} (%p%)")
        self.status_label.setText(message)
        self.log_view.append(f"[{progress*100:.0f}%] {message}")
        self.log_view.ensureCursorVisible()

    @Slot(object)
    def _on_finished(self, project: AssetListProject):
        self.project = project
        self._display_results(project)
        self.analyze_btn.setEnabled(True)
        self.drop_zone.setEnabled(True)
        self.settings_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.open_output_btn.setEnabled(True)
        self.status_label.setText(f"Completato! {project.summary.get('total_assets', 0)} asset generati.")
        self.log_view.append("✅ Analisi completata con successo!")

    @Slot(str)
    def _on_error(self, error: str):
        self.analyze_btn.setEnabled(True)
        self.drop_zone.setEnabled(True)
        self.settings_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Errore durante l'analisi")
        self.log_view.append(f"❌ ERRORE: {error}")
        QMessageBox.critical(self, "Errore", f"Analisi fallita:\n{error}")

    def _display_results(self, project: AssetListProject):
        # Populate asset tree
        self.asset_tree.populate(project.assets)

        # Update summary
        self.summary_label.setText(
            f"Totale: {project.summary.get('total_assets', 0)}  |  "
            f"✅ Hai: {project.summary.get('have', 0)}  |  "
            f"🔴 Serve: {project.summary.get('need', 0)}  |  "
            f"❓ Senza desc: {project.summary.get('missing_descriptions', 0)}  |  "
            f"⭐ Opzionali: {project.summary.get('optional', 0)}"
        )

        # Load markdown
        md_path = self.config.output_dir / project.project / "assetlist.md"
        if md_path.exists():
            self.md_view.setPlainText(md_path.read_text(encoding="utf-8"))

        self.tabs.setCurrentIndex(0)

    def _apply_filters(self):
        type_filter = self.type_filter.currentData() or ""
        status_filter = self.status_filter.currentData() or ""
        search_text = self.search_box.text()

        if self.show_missing_only.isChecked():
            status_filter = "need"

        self.asset_tree.filter_assets(type_filter, status_filter, search_text)

    def _show_settings(self):
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.log_view.append("⚙️ Impostazioni aggiornate")

    def _scan_media_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Seleziona cartella media")
        if folder:
            from ..core.media_index import create_default_index
            media_dir = Path(folder)
            index = create_default_index(media_dir)
            self.config.media_index_path = media_dir / "index.json"
            self.log_view.append(f"📁 Indice media aggiornato: {len(index._index.get('files', []))} file")

    def _open_output_folder(self):
        if self.project:
            output_dir = self.config.output_dir / self.project.project
            if sys.platform == "darwin":
                import subprocess
                subprocess.run(["open", str(output_dir)])
            elif sys.platform == "win32":
                import os
                os.startfile(output_dir)
            else:
                import subprocess
                subprocess.run(["xdg-open", str(output_dir)])

    def _show_about(self):
        QMessageBox.about(self, "AssetList", 
            "AssetList v0.1.0\n\n"
            "Genera liste della spesa precise per la produzione video.\n\n"
            "Trascina un file audio/video → Analisi automatica → Lista asset pronta.\n\n"
            "Built with Python + PySide6 + faster-whisper + LLM")


def main():
    """Entry point for the GUI application."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("AssetList")
    app.setApplicationVersion("0.1.0")

    # Set application style
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()