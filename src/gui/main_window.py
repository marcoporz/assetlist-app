"""Main GUI window for AssetList application."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QThread, Signal, Slot, QSize, QUrl, QTimer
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


# Translation dictionary
TRANSLATIONS = {
    "en": {
        # Main window
        "app_title": "AssetList - Video Production Asset Planner",
        "window_title": "AssetList",
        "drop_zone_text": "Drag & drop your audio/video file here\n\nor click to browse",
        "drop_zone_hint": "Supports: MP4, MOV, MKV, WebM, AVI, WAV, MP3, M4A, FLAC, OGG, OPUS",
        "analyze_btn": "🔍 Analyze & Generate Asset List",
        "settings_btn": "⚙️ Settings",
        "open_output_btn": "📂 Open Output Folder",
        "status_ready": "Ready. Drag an audio/video file to start.",
        "status_file_selected": "File selected: {name}\nClick 'Analyze' to generate the asset list.",
        "status_analyzing": "Starting analysis...",
        "status_complete": "Done! {count} assets generated.",
        "status_error": "Error during analysis",
        "progress_init": "Initializing...",
        "progress_extract": "Extracting audio...",
        "progress_transcribe": "Transcribing with Whisper...",
        "progress_segment": "Segmenting transcript...",
        "progress_analyze": "Analyzing content & planning assets...",
        "progress_build": "Building project...",
        "progress_sync": "Syncing with media library...",
        "progress_export": "Exporting results...",
        "progress_done": "Complete!",
        "log_complete": "✅ Analysis completed successfully!",
        "log_settings_updated": "⚙️ Settings updated",
        "log_media_indexed": "📁 Media index updated: {count} files",
        "error_no_file": "Please select a valid audio/video file first.",
        "error_analysis_failed": "Analysis failed:\n{error}",
        "about_text": "AssetList v0.1.0\n\nGenerates precise asset shopping lists for video production.\n\nDrag an audio/video file → Automatic analysis → Ready-to-use asset list.\n\nBuilt with Python + PySide6 + faster-whisper + LLM",

        # Tabs
        "tab_assets": "📋 Asset List",
        "tab_shopping": "🛒 Shopping List",
        "tab_markdown": "📝 Markdown",
        "tab_log": "📜 Log",

        # Shopping list specific
        "filter_only_need": "Only need-to-find",

        # Asset tree
        "tree_headers": ["✅", "Start", "Type", "Layer", "Intent", "Status", "Description", "Why", "Keywords", "Dur.", "Sources", "Notes"],
        "filter_type": "Filter type:",
        "filter_status": "Status:",
        "filter_search": "Search:",
        "filter_search_hint": "Search in description, rationale, keywords, notes...",
        "filter_missing_only": "Missing only",
        "summary_text": "Total: {total}  |  ✅ Have: {have}  |  🔴 Need: {need}  |  ❓ No desc: {missing}  |  ⭐ Optional: {optional}",
        "status_have": "✅ Have",
        "status_need": "🔴 Need",
        "status_missing": "❓ No desc",
        "status_optional": "⭐ Optional",

        # Settings dialog
        "settings_title": "Analysis Settings",
        "settings_transcription": "🎙️ Transcription",
        "settings_llm": "🤖 LLM Analysis",
        "settings_output": "📁 Output",
        "setting_whisper_model": "Whisper Model:",
        "setting_language": "Language (transcription):",
        "setting_device": "Device:",
        "setting_compute_type": "Compute Type:",
        "setting_llm_engine": "LLM Engine:",
        "setting_ollama_model": "Ollama Model:",
        "setting_ollama_host": "Ollama Host:",
        "setting_openai_key": "OpenAI API Key:",
        "setting_openai_model": "OpenAI Model:",
        "setting_anthropic_key": "Anthropic API Key:",
        "setting_anthropic_model": "Anthropic Model:",
        "setting_project_name": "Project Name:",
        "setting_output_dir": "Output Directory:",
        "setting_gen_json": "Generate JSON",
        "setting_gen_md": "Generate Markdown",
        "setting_gen_csv": "Generate CSV",
        "setting_auto_sync": "Auto-sync with media/index.json",
        "setting_media_index": "Media Index Path:",
        "setting_ui_language": "UI Language:",
        "btn_ok": "OK",
        "btn_cancel": "Cancel",

        # Menu
        "menu_file": "File",
        "menu_open": "Open File...",
        "menu_exit": "Exit",
        "menu_tools": "Tools",
        "menu_settings": "Settings...",
        "menu_scan_media": "Scan Media Folder...",
        "menu_help": "Help",
        "menu_about": "About",

        # Dialogs
        "scan_media_title": "Select Media Folder",
        "about_title": "About AssetList",
    },
    "it": {
        # Main window
        "app_title": "AssetList - Pianificatore Asset per Produzione Video",
        "window_title": "AssetList",
        "drop_zone_text": "Trascina qui il tuo file audio/video\n\noppure clicca per selezionare",
        "drop_zone_hint": "Supportati: MP4, MOV, MKV, WebM, AVI, WAV, MP3, M4A, FLAC, OGG, OPUS",
        "analyze_btn": "🔍 Analizza e Genera Lista Asset",
        "settings_btn": "⚙️ Impostazioni",
        "open_output_btn": "📂 Apri Cartella Output",
        "status_ready": "Pronto. Trascina un file audio/video per iniziare.",
        "status_file_selected": "File selezionato: {name}\nClicca 'Analizza' per generare la lista asset.",
        "status_analyzing": "Avvio analisi...",
        "status_complete": "Completato! {count} asset generati.",
        "status_error": "Errore durante l'analisi",
        "progress_init": "Inizializzazione...",
        "progress_extract": "Estrazione audio...",
        "progress_transcribe": "Trascrizione con Whisper...",
        "progress_segment": "Segmentazione transcript...",
        "progress_analyze": "Analisi contenuto e pianificazione asset...",
        "progress_build": "Costruzione progetto...",
        "progress_sync": "Sincronizzazione libreria media...",
        "progress_export": "Esportazione risultati...",
        "progress_done": "Completato!",
        "log_complete": "✅ Analisi completata con successo!",
        "log_settings_updated": "⚙️ Impostazioni aggiornate",
        "log_media_indexed": "📁 Indice media aggiornato: {count} file",
        "error_no_file": "Seleziona prima un file audio/video valido.",
        "error_analysis_failed": "Analisi fallita:\n{error}",
        "about_text": "AssetList v0.1.0\n\nGenera liste della spesa precise per la produzione video.\n\nTrascina un file audio/video → Analisi automatica → Lista asset pronta.\n\nBuilt with Python + PySide6 + faster-whisper + LLM",

        # Tabs
        "tab_assets": "📋 Lista Asset",
        "tab_shopping": "🛒 Lista della Spesa",
        "tab_markdown": "📝 Markdown",
        "tab_log": "📜 Log",

        # Shopping list specific
        "filter_only_need": "Solo da trovare",

        # Asset tree
        "tree_headers": ["✅", "Inizio", "Tipo", "Livello", "Intento", "Stato", "Descrizione", "Perché", "Parole chiave", "Durata", "Fonti", "Note"],
        "filter_type": "Filtro tipo:",
        "filter_status": "Stato:",
        "filter_search": "Cerca:",
        "filter_search_hint": "Cerca in descrizione, motivazione, parole chiave, note...",
        "filter_missing_only": "Solo mancanti",
        "summary_text": "Totale: {total}  |  ✅ Hai: {have}  |  🔴 Serve: {need}  |  ❓ Senza desc: {missing}  |  ⭐ Opzionali: {optional}",
        "status_have": "✅ Hai",
        "status_need": "🔴 Serve",
        "status_missing": "❓ Desc?",
        "status_optional": "⭐ Opz.",

        # Settings dialog
        "settings_title": "Impostazioni Analisi",
        "settings_transcription": "🎙️ Trascrizione",
        "settings_llm": "🤖 Analisi LLM",
        "settings_output": "📁 Output",
        "setting_whisper_model": "Modello Whisper:",
        "setting_language": "Lingua (trascrizione):",
        "setting_device": "Device:",
        "setting_compute_type": "Compute Type:",
        "setting_llm_engine": "Motore LLM:",
        "setting_ollama_model": "Modello Ollama:",
        "setting_ollama_host": "Host Ollama:",
        "setting_openai_key": "OpenAI API Key:",
        "setting_openai_model": "Modello OpenAI:",
        "setting_anthropic_key": "Anthropic API Key:",
        "setting_anthropic_model": "Modello Anthropic:",
        "setting_project_name": "Nome Progetto:",
        "setting_output_dir": "Cartella Output:",
        "setting_gen_json": "Genera JSON",
        "setting_gen_md": "Genera Markdown",
        "setting_gen_csv": "Genera CSV",
        "setting_auto_sync": "Sincronizza automaticamente con media/index.json",
        "setting_media_index": "Percorso media/index.json:",
        "setting_ui_language": "Lingua interfaccia:",
        "btn_ok": "OK",
        "btn_cancel": "Annulla",

        # Menu
        "menu_file": "File",
        "menu_open": "Apri file...",
        "menu_exit": "Esci",
        "menu_tools": "Strumenti",
        "menu_settings": "Impostazioni...",
        "menu_scan_media": "Scansiona cartella media...",
        "menu_help": "Aiuto",
        "menu_about": "Informazioni",

        # Dialogs
        "scan_media_title": "Seleziona cartella media",
        "about_title": "Informazioni su AssetList",
    }
}


def tr(key: str, lang: str = "en", **kwargs) -> str:
    """Get translated string."""
    t = TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)
    if kwargs:
        return t.format(**kwargs)
    return t


class DropZone(QFrame):
    """Drag-and-drop zone for audio/video files."""

    file_dropped = Signal(Path)

    def __init__(self, parent=None, lang: str = "en"):
        super().__init__(parent)
        self.lang = lang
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

        self.text_label = QLabel(tr("drop_zone_text", lang))
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_label.setWordWrap(True)
        font = QFont()
        font.setPointSize(12)
        self.text_label.setFont(font)

        self.hint_label = QLabel(tr("drop_zone_hint", lang))
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_label.setStyleSheet("color: #888; font-size: 10pt;")
        self.hint_label.setWordWrap(True)

        layout.addWidget(icon_label)
        layout.addWidget(self.text_label)
        layout.addWidget(self.hint_label)

        self.file_path: Path | None = None
        self._drag_active = False

    def set_language(self, lang: str):
        self.lang = lang
        self.text_label.setText(tr("drop_zone_text", lang))
        self.hint_label.setText(tr("drop_zone_hint", lang))
        if self.file_path:
            self.text_label.setText(f"📁 {self.file_path.name}\n({self.file_path.stat().st_size / 1e6:.1f} MB)")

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
            self, tr("menu_open", self.lang),
            "", "Media Files (*.mp4 *.mov *.mkv *.webm *.avi *.wav *.mp3 *.m4a *.flac *.ogg *.opus)"
        )
        if path:
            self.set_file(Path(path))
            self.file_dropped.emit(Path(path))


class SettingsDialog(QDialog):
    """Settings dialog for pipeline configuration."""

    def __init__(self, config: AnalysisConfig, parent=None, lang: str = "en"):
        super().__init__(parent)
        self.lang = lang
        self.setWindowTitle(tr("settings_title", lang))
        self.setModal(True)
        self.resize(500, 700)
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
        trans_layout.addRow(tr("setting_whisper_model", self.lang), self.whisper_model)

        self.language = QComboBox()
        self.language.addItems(["auto", "en", "it", "es", "fr", "de", "pt", "zh", "ja", "ko"])
        self.language.setCurrentText(self.config.language or "auto")
        self.language.setEditable(True)
        trans_layout.addRow(tr("setting_language", self.lang), self.language)

        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        self.device.setCurrentText(self.config.device)
        trans_layout.addRow(tr("setting_device", self.lang), self.device)

        self.compute_type = QComboBox()
        self.compute_type.addItems(["auto", "int8", "float16", "float32"])
        self.compute_type.setCurrentText(self.config.compute_type)
        trans_layout.addRow(tr("setting_compute_type", self.lang), self.compute_type)

        tabs.addTab(trans_tab, tr("settings_transcription", self.lang))

        # LLM tab
        llm_tab = QWidget()
        llm_layout = QFormLayout(llm_tab)

        self.llm_engine = QComboBox()
        self.llm_engine.addItems([e.value for e in LLMEngine])
        self.llm_engine.setCurrentText(self.config.llm_engine.value)
        self.llm_engine.currentTextChanged.connect(self._on_engine_change)
        llm_layout.addRow(tr("setting_llm_engine", self.lang), self.llm_engine)

        self.ollama_model = QLineEdit(self.config.ollama_model)
        llm_layout.addRow(tr("setting_ollama_model", self.lang), self.ollama_model)

        self.ollama_host = QLineEdit(self.config.ollama_host)
        llm_layout.addRow(tr("setting_ollama_host", self.lang), self.ollama_host)

        self.openai_key = QLineEdit(self.config.openai_api_key or "")
        self.openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        llm_layout.addRow(tr("setting_openai_key", self.lang), self.openai_key)

        self.openai_model = QLineEdit(self.config.openai_model)
        llm_layout.addRow(tr("setting_openai_model", self.lang), self.openai_model)

        self.anthropic_key = QLineEdit(self.config.anthropic_api_key or "")
        self.anthropic_key.setEchoMode(QLineEdit.EchoMode.Password)
        llm_layout.addRow(tr("setting_anthropic_key", self.lang), self.anthropic_key)

        self.anthropic_model = QLineEdit(self.config.anthropic_model)
        llm_layout.addRow(tr("setting_anthropic_model", self.lang), self.anthropic_model)

        tabs.addTab(llm_tab, tr("settings_llm", self.lang))

        # Output tab
        out_tab = QWidget()
        out_layout = QFormLayout(out_tab)

        self.project_name = QLineEdit(self.config.project_name or "")
        out_layout.addRow(tr("setting_project_name", self.lang), self.project_name)

        self.output_dir = QLineEdit(str(self.config.output_dir))
        out_layout.addRow(tr("setting_output_dir", self.lang), self.output_dir)

        self.gen_json = QCheckBox(tr("setting_gen_json", self.lang))
        self.gen_json.setChecked(self.config.generate_json)
        out_layout.addRow(self.gen_json)

        self.gen_md = QCheckBox(tr("setting_gen_md", self.lang))
        self.gen_md.setChecked(self.config.generate_markdown)
        out_layout.addRow(self.gen_md)

        self.gen_csv = QCheckBox(tr("setting_gen_csv", self.lang))
        self.gen_csv.setChecked(self.config.generate_csv)
        out_layout.addRow(self.gen_csv)

        self.auto_sync = QCheckBox(tr("setting_auto_sync", self.lang))
        self.auto_sync.setChecked(self.config.auto_sync)
        out_layout.addRow(self.auto_sync)

        self.media_index_path = QLineEdit(str(self.config.media_index_path) if self.config.media_index_path else "")
        out_layout.addRow(tr("setting_media_index", self.lang), self.media_index_path)

        # UI Language
        self.ui_language = QComboBox()
        self.ui_language.addItems(["English", "Italiano"])
        self.ui_language.setCurrentText("English" if self.config.ui_language == "en" else "Italiano")
        out_layout.addRow(tr("setting_ui_language", self.lang), self.ui_language)

        tabs.addTab(out_tab, tr("settings_output", self.lang))

        layout.addWidget(tabs)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("btn_ok", self.lang))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("btn_cancel", self.lang))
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
        self.config.ui_language = "en" if self.ui_language.currentText() == "English" else "it"

        self.accept()


class AssetTreeWidget(QTreeWidget):
    """Tree widget for displaying assets with filtering."""

    def __init__(self, parent=None, lang: str = "en"):
        super().__init__(parent)
        self.lang = lang
        headers = TRANSLATIONS[lang]["tree_headers"]
        self.setHeaderLabels(headers)
        self.setAlternatingRowColors(True)
        self.setRootIsDecorated(False)
        self.setSortingEnabled(True)
        self.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)

        header = self.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, 36)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(1, 70)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(2, 85)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(3, 65)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)   # Intent
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(5, 85)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)   # Description
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)   # Why
        header.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(8, 140)
        header.setSectionResizeMode(9, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(9, 60)
        header.setSectionResizeMode(10, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(10, 140)
        header.setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)  # Notes

    def set_language(self, lang: str):
        self.lang = lang
        headers = TRANSLATIONS[lang]["tree_headers"]
        self.setHeaderLabels(headers)

    @staticmethod
    def _value(value) -> str:
        return value.value if hasattr(value, "value") else str(value)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        minutes = int(seconds // 60)
        rest = seconds - minutes * 60
        return f"{minutes:02d}:{rest:04.1f}"

    def populate(self, assets: list[Asset]):
        self.clear()
        for asset in assets:
            item = QTreeWidgetItem()
            asset_status = self._value(asset.status)
            checkbox = "☑️" if asset_status == AssetStatus.HAVE.value else "☐"
            item.setText(0, checkbox)
            item.setText(1, self._fmt_time(asset.start))
            item.setText(2, self._value(asset.type))
            item.setText(3, asset.layer)
            item.setText(4, asset.intent or asset.description)
            status_text = {
                AssetStatus.HAVE.value: tr("status_have", self.lang),
                AssetStatus.NEED.value: tr("status_need", self.lang),
                AssetStatus.MISSING_DESC.value: tr("status_missing", self.lang),
                AssetStatus.OPTIONAL.value: tr("status_optional", self.lang),
            }.get(asset_status, "?")
            item.setText(5, status_text)
            item.setText(6, asset.description)
            item.setText(7, asset.rationale)
            item.setText(8, ", ".join(asset.keywords[:5]))
            item.setText(9, f"{asset.duration_est:.1f}s")
            item.setText(10, ", ".join(asset.suggested_sources[:3]))
            item.setText(11, asset.notes)
            item.setToolTip(
                4,
                f"ID: {asset.id}\nRole: {self._value(asset.role)}\n"
                f"Animation: {asset.animation}\nTransition: {asset.transition_in}\n"
                f"Text: {asset.text_overlay or '—'}\nPriority: {self._value(asset.priority)}",
            )

            # Color by status
            if asset_status == AssetStatus.HAVE.value:
                for col in range(12):
                    item.setBackground(col, Qt.GlobalColor.green)
            elif asset_status == AssetStatus.NEED.value:
                for col in range(12):
                    item.setBackground(col, Qt.GlobalColor.red)
            elif asset_status == AssetStatus.MISSING_DESC.value:
                for col in range(12):
                    item.setBackground(col, Qt.GlobalColor.yellow)

            item.setData(1, Qt.ItemDataRole.UserRole, asset)
            self.addTopLevelItem(item)

    def filter_assets(self, type_filter: str = "", status_filter: str = "", search_text: str = ""):
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            asset: Asset = item.data(1, Qt.ItemDataRole.UserRole)
            show = True

            if type_filter and self._value(asset.type) != type_filter:
                show = False
            if status_filter and self._value(asset.status) != status_filter:
                show = False
            if search_text:
                text = (
                    f"{asset.description} {asset.rationale} {asset.intent} {asset.layer} "
                    f"{asset.text_overlay or ''} {asset.animation} {asset.transition_in} "
                    f"{' '.join(asset.keywords)} {asset.notes}"
                ).lower()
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
        self.lang = "en"  # Default language
        self.setWindowTitle(TRANSLATIONS[self.lang]["window_title"])
        self.resize(1400, 850)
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

        self.drop_zone = DropZone(lang=self.lang)
        self.drop_zone.file_dropped.connect(self._on_file_dropped)
        left_layout.addWidget(self.drop_zone)

        # Controls
        controls_group = QGroupBox()
        controls_layout = QHBoxLayout(controls_group)

        self.analyze_btn = QPushButton(tr("analyze_btn", self.lang))
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.clicked.connect(self._start_analysis)
        self.analyze_btn.setMinimumHeight(40)
        controls_layout.addWidget(self.analyze_btn)

        self.settings_btn = QPushButton(tr("settings_btn", self.lang))
        self.settings_btn.clicked.connect(self._show_settings)
        controls_layout.addWidget(self.settings_btn)

        self.open_output_btn = QPushButton(tr("open_output_btn", self.lang))
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self._open_output_folder)
        controls_layout.addWidget(self.open_output_btn)

        left_layout.addWidget(controls_group)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        left_layout.addWidget(self.progress_bar)

        self.status_label = QLabel(tr("status_ready", self.lang))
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
        filter_layout.addWidget(QLabel(tr("filter_type", self.lang)))
        self.type_filter = QComboBox()
        self.type_filter.addItem(tr("filter_type", self.lang).replace(":", ""), "")
        for asset_type in AssetType:
            self.type_filter.addItem(asset_type.value, asset_type.value)
        self.type_filter.currentTextChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.type_filter)

        filter_layout.addWidget(QLabel(tr("filter_status", self.lang)))
        self.status_filter = QComboBox()
        self.status_filter.addItem(tr("filter_status", self.lang).replace(":", ""), "")
        for asset_status in AssetStatus:
            self.status_filter.addItem(asset_status.value, asset_status.value)
        self.status_filter.currentTextChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.status_filter)

        filter_layout.addWidget(QLabel(tr("filter_search", self.lang)))
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText(tr("filter_search_hint", self.lang))
        self.search_box.textChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.search_box)

        self.show_missing_only = QCheckBox(tr("filter_missing_only", self.lang))
        self.show_missing_only.toggled.connect(self._apply_filters)
        filter_layout.addWidget(self.show_missing_only)

        filter_layout.addStretch()
        assets_layout.addLayout(filter_layout)

        self.asset_tree = AssetTreeWidget(lang=self.lang)
        assets_layout.addWidget(self.asset_tree)

        # Summary labels
        self.summary_label = QLabel("")
        self.summary_label.setStyleSheet("font-weight: bold; padding: 5px;")
        assets_layout.addWidget(self.summary_label)

        self.tabs.addTab(assets_widget, tr("tab_assets", self.lang))

        # Shopping List tab (visual assets only)
        shopping_widget = QWidget()
        shopping_layout = QVBoxLayout(shopping_widget)

        shopping_filter_layout = QHBoxLayout()
        shopping_filter_layout.addWidget(QLabel(tr("filter_type", self.lang)))
        self.shopping_type_filter = QComboBox()
        self.shopping_type_filter.addItem(tr("filter_type", self.lang).replace(":", ""), "")
        for asset_type in AssetType:
            if asset_type.value in {"clip", "image", "logo", "screenshot", "text", "ui", "png"}:
                self.shopping_type_filter.addItem(asset_type.value, asset_type.value)
        self.shopping_type_filter.currentTextChanged.connect(self._apply_shopping_filters)
        shopping_filter_layout.addWidget(self.shopping_type_filter)

        shopping_filter_layout.addWidget(QLabel(tr("filter_status", self.lang)))
        self.shopping_status_filter = QComboBox()
        self.shopping_status_filter.addItem(tr("filter_status", self.lang).replace(":", ""), "")
        for asset_status in AssetStatus:
            self.shopping_status_filter.addItem(asset_status.value, asset_status.value)
        self.shopping_status_filter.currentTextChanged.connect(self._apply_shopping_filters)
        shopping_filter_layout.addWidget(self.shopping_status_filter)

        shopping_filter_layout.addWidget(QLabel(tr("filter_search", self.lang)))
        self.shopping_search_box = QLineEdit()
        self.shopping_search_box.setPlaceholderText(tr("filter_search_hint", self.lang))
        self.shopping_search_box.textChanged.connect(self._apply_shopping_filters)
        shopping_filter_layout.addWidget(self.shopping_search_box)

        self.shopping_show_missing = QCheckBox(tr("filter_only_need", self.lang))
        self.shopping_show_missing.toggled.connect(self._apply_shopping_filters)
        shopping_filter_layout.addWidget(self.shopping_show_missing)

        shopping_filter_layout.addStretch()
        shopping_layout.addLayout(shopping_filter_layout)

        self.shopping_tree = AssetTreeWidget(lang=self.lang)
        shopping_layout.addWidget(self.shopping_tree)

        self.shopping_summary = QLabel("")
        self.shopping_summary.setStyleSheet("font-weight: bold; padding: 5px;")
        shopping_layout.addWidget(self.shopping_summary)

        self.tabs.addTab(shopping_widget, tr("tab_shopping", self.lang))

        # Markdown tab
        self.md_view = QTextEdit()
        self.md_view.setReadOnly(True)
        self.md_view.setFont(QFont("Monospace", 10))
        self.tabs.addTab(self.md_view, tr("tab_markdown", self.lang))

        # Log tab
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Monospace", 9))
        self.tabs.addTab(self.log_view, tr("tab_log", self.lang))

        top_splitter.addWidget(self.tabs)
        top_splitter.setSizes([450, 950])

        layout.addWidget(top_splitter)

    def _setup_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu(tr("menu_file", self.lang))
        open_action = QAction(tr("menu_open", self.lang), self)
        open_action.triggered.connect(self.drop_zone.browse_file)
        file_menu.addAction(open_action)

        file_menu.addSeparator()
        exit_action = QAction(tr("menu_exit", self.lang), self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = menubar.addMenu(tr("menu_tools", self.lang))
        settings_action = QAction(tr("menu_settings", self.lang), self)
        settings_action.triggered.connect(self._show_settings)
        tools_menu.addAction(settings_action)

        scan_media_action = QAction(tr("menu_scan_media", self.lang), self)
        scan_media_action.triggered.connect(self._scan_media_folder)
        tools_menu.addAction(scan_media_action)

        help_menu = menubar.addMenu(tr("menu_help", self.lang))
        about_action = QAction(tr("menu_about", self.lang), self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _update_ui_language(self):
        """Update all UI text to current language."""
        self.setWindowTitle(TRANSLATIONS[self.lang]["window_title"])
        self.drop_zone.set_language(self.lang)
        self.analyze_btn.setText(tr("analyze_btn", self.lang))
        self.settings_btn.setText(tr("settings_btn", self.lang))
        self.open_output_btn.setText(tr("open_output_btn", self.lang))
        self.status_label.setText(tr("status_ready", self.lang))
        self.tabs.setTabText(0, tr("tab_assets", self.lang))
        self.tabs.setTabText(1, tr("tab_shopping", self.lang))
        self.tabs.setTabText(2, tr("tab_markdown", self.lang))
        self.tabs.setTabText(3, tr("tab_log", self.lang))
        self.asset_tree.set_language(self.lang)
        self.shopping_tree.set_language(self.lang)
        self.type_filter.setItemText(0, tr("filter_type", self.lang).replace(":", ""))
        self.status_filter.setItemText(0, tr("filter_status", self.lang).replace(":", ""))
        self.search_box.setPlaceholderText(tr("filter_search_hint", self.lang))
        self.show_missing_only.setText(tr("filter_missing_only", self.lang))
        self.shopping_type_filter.setItemText(0, tr("filter_type", self.lang).replace(":", ""))
        self.shopping_status_filter.setItemText(0, tr("filter_status", self.lang).replace(":", ""))
        self.shopping_search_box.setPlaceholderText(tr("filter_search_hint", self.lang))
        self.shopping_show_missing.setText(tr("filter_only_need", self.lang))
        self._rebuild_menus()

    def _rebuild_menus(self):
        menubar = self.menuBar()
        menubar.clear()
        self._setup_menu()

    @Slot(Path)
    def _on_file_dropped(self, path: Path):
        self.config.source_path = path
        self.analyze_btn.setEnabled(True)
        self.status_label.setText(tr("status_file_selected", self.lang, name=path.name))
        self.tabs.setCurrentIndex(0)

    def _start_analysis(self):
        if not self.config.source_path or not self.config.source_path.exists():
            QMessageBox.warning(self, "Error", tr("error_no_file", self.lang))
            return

        # Disable UI during analysis
        self.analyze_btn.setEnabled(False)
        self.drop_zone.setEnabled(False)
        self.settings_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(tr("status_analyzing", self.lang))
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
        # Map internal progress messages to translated ones
        msg_map = {
            "Initializing...": tr("progress_init", self.lang),
            "Extracting audio...": tr("progress_extract", self.lang),
            "Transcribing with Whisper...": tr("progress_transcribe", self.lang),
            "Segmenting transcript...": tr("progress_segment", self.lang),
            "Analyzing content & planning assets...": tr("progress_analyze", self.lang),
            "Building project...": tr("progress_build", self.lang),
            "Syncing with media library...": tr("progress_sync", self.lang),
            "Exporting results...": tr("progress_export", self.lang),
            "Complete!": tr("progress_done", self.lang),
        }
        display_msg = msg_map.get(message, message)

        # Defer UI updates to avoid recursive repaint issues
        def update_ui():
            self.progress_bar.setValue(int(progress * 100))
            self.progress_bar.setFormat(f"{display_msg} (%p%)")
            self.status_label.setText(display_msg)
            self.log_view.append(f"[{progress*100:.0f}%] {display_msg}")
            self.log_view.ensureCursorVisible()

        QTimer.singleShot(0, update_ui)

    @Slot(object)
    def _on_finished(self, project: AssetListProject):
        self.project = project
        self._display_results(project)
        self.analyze_btn.setEnabled(True)
        self.drop_zone.setEnabled(True)
        self.settings_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.open_output_btn.setEnabled(True)
        self.status_label.setText(tr("status_complete", self.lang, count=project.summary.get('total_assets', 0)))
        self.log_view.append(tr("log_complete", self.lang))

    @Slot(str)
    def _on_error(self, error: str):
        self.analyze_btn.setEnabled(True)
        self.drop_zone.setEnabled(True)
        self.settings_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(tr("status_error", self.lang))
        self.log_view.append(f"❌ ERROR: {error}")
        QMessageBox.critical(self, "Error", tr("error_analysis_failed", self.lang, error=error))

    def _display_results(self, project: AssetListProject):
        # Populate asset tree (per-beat assets + global music bed)
        self.asset_tree.populate(project.all_assets())

        # Populate shopping list (visual assets only)
        visual_assets = [a for a in project.all_assets() if self._value(a.type) in {"clip", "image", "logo", "screenshot", "text", "ui", "png"}]
        self.shopping_tree.populate(visual_assets)

        # Update summaries
        self.summary_label.setText(tr("summary_text", self.lang,
            total=project.summary.get('total_assets', 0),
            have=project.summary.get('have', 0),
            need=project.summary.get('need', 0),
            missing=project.summary.get('missing_descriptions', 0),
            optional=project.summary.get('optional', 0)
        ))

        visual_have = sum(1 for a in visual_assets if self._value(a.status) == AssetStatus.HAVE.value)
        visual_need = sum(1 for a in visual_assets if self._value(a.status) == AssetStatus.NEED.value)
        self.shopping_summary.setText(f"Visual assets: {len(visual_assets)}  |  ✅ Have: {visual_have}  |  🔴 Need: {visual_need}")

        # Load markdown
        md_path = self.config.output_dir / project.project / "assetlist.md"
        if md_path.exists():
            self.md_view.setPlainText(md_path.read_text(encoding="utf-8"))

        self.tabs.setCurrentIndex(1)  # Open shopping list by default

    def _apply_filters(self):
        type_filter = self.type_filter.currentData() or ""
        status_filter = self.status_filter.currentData() or ""
        search_text = self.search_box.text()

        if self.show_missing_only.isChecked():
            status_filter = "need"

        self.asset_tree.filter_assets(type_filter, status_filter, search_text)

    def _apply_shopping_filters(self):
        type_filter = self.shopping_type_filter.currentData() or ""
        status_filter = self.shopping_status_filter.currentData() or ""
        search_text = self.shopping_search_box.text()

        if self.shopping_show_missing.isChecked():
            status_filter = "need"

        self.shopping_tree.filter_assets(type_filter, status_filter, search_text)

    @staticmethod
    def _value(value) -> str:
        return value.value if hasattr(value, "value") else str(value)

    def _show_settings(self):
        dialog = SettingsDialog(self.config, self, self.lang)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            # Check if language changed
            new_lang = self.config.ui_language
            if new_lang != self.lang:
                self.lang = new_lang
                self._update_ui_language()
            self.log_view.append(tr("log_settings_updated", self.lang))

    def _scan_media_folder(self):
        folder = QFileDialog.getExistingDirectory(self, tr("scan_media_title", self.lang))
        if folder:
            from ..core.media_index import create_default_index
            media_dir = Path(folder)
            index = create_default_index(media_dir)
            self.config.media_index_path = media_dir / "index.json"
            self.log_view.append(tr("log_media_indexed", self.lang, count=len(index._index.get('files', []))))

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
        QMessageBox.about(self, tr("about_title", self.lang),
            tr("about_text", self.lang))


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