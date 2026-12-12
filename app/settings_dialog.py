"""Grouped application preferences, edited as a draft until Apply."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nicegui import ui

from app.color_controls import configure_color_picker
from app.export_settings import (
    CACHE_FILE_FORMAT_OPTIONS,
    COMPRESSION_OPTIONS,
    DEFAULT_CONVERSION_MEMORY_LIMIT_MB,
    MAX_CACHE_MEMORY_LIMIT_MB,
    MAX_CONTROL_FONT_SIZE_PX,
    MAX_CONVERSION_MEMORY_LIMIT_MB,
    MAX_MEMORY_LIMIT_GIB,
    MAX_PREVIEW_POINTS,
    MIN_CONTROL_FONT_SIZE_PX,
    MIN_MEMORY_LIMIT_GIB,
    MIN_PREVIEW_POINTS,
    ExportSettings,
    get_export_settings,
)
from app.field_hints import field_hint
from app.icons import RESET_ICON
from app.notifications import notify
from app.result_naming import NAME_STYLE_OPTIONS
from app.theme import normalize_theme_color
from dnascape._resources import MIB, MemoryPolicy, hosted, local_memory_status, memory_status


@dataclass
class SettingsDialog:
    dialog: Any
    controls: dict[str, Any]
    apply_button: Any = None
    _applied_values: dict[str, Any] = field(default_factory=dict, repr=False)
    _refresh_memory: Callable[[], None] | None = field(default=None, repr=False)

    @property
    def has_changes(self) -> bool:
        return any(
            control.value != self._applied_values.get(key)
            for key, control in self.controls.items()
        )

    def refresh_apply(self) -> None:
        if self.apply_button is not None:
            self.apply_button.enable() if self.has_changes else self.apply_button.disable()

    def load(self, settings: ExportSettings) -> None:
        self._applied_values = {
            key: getattr(settings, key) for key in self.controls
        }
        for key, control in self.controls.items():
            control.set_value(getattr(settings, key))
        if self._refresh_memory is not None:
            self._refresh_memory()
        self.refresh_apply()

    def restore_defaults(self) -> None:
        defaults = ExportSettings()
        for key, control in self.controls.items():
            control.set_value(getattr(defaults, key))
        if self._refresh_memory is not None:
            self._refresh_memory()
        self.refresh_apply()

    def open(self) -> None:
        self.load(get_export_settings())
        self.dialog.open()


def settings_dialog(*, on_apply: Callable[[], None]) -> SettingsDialog:
    settings = get_export_settings()
    controls: dict[str, Any] = {}

    def request_close() -> None:
        if editor.has_changes:
            unsaved_dialog.open()
        else:
            dialog.close()

    def switch(key: str, label: str, marker: str) -> None:
        controls[key] = (
            ui.switch(label, value=getattr(settings, key))
            .props("dense left-label")
            .classes("dn-settings-switch")
            .mark(marker)
        )

    def select(key: str, label: str, options: dict[str, str], marker: str) -> None:
        controls[key] = (
            ui.select(options, value=getattr(settings, key), label=label)
            .props("dense options-dense")
            .classes("dn-field")
            .mark(marker)
        )

    with (
        ui.dialog().props("persistent").mark("settings-dialog") as dialog,
        ui.card().classes("dn-settings-dialog"),
    ):
        with ui.row().classes("dn-settings-dialog-head"):
            ui.label("Settings").classes("dn-panel-title")
            ui.space()
            ui.button(icon="close", on_click=request_close).props(
                'flat round dense aria-label="Close settings"'
            ).mark("settings-close")
        with ui.column().classes("dn-settings-section"):
            ui.label("Interface").classes("dn-setting-group-title")
            with ui.element("div").classes("dn-settings-interface-grid"):
                switch("preserve_page_state", "Keep settings and results between pages", "settings-preserve-page-state")
                switch("show_examples", "Example links", "settings-show-examples")
                switch("show_field_hints", "Field hover hints", "settings-show-field-hints")
                switch("show_help", "Field help", "settings-show-help")
                switch("dev_mode", "Developer mode", "settings-dev-mode")
        with ui.column().classes("dn-settings-section"):
            ui.label("Visualisation").classes("dn-setting-group-title")
            with ui.element("div").classes("dn-settings-grid"):
                controls["theme_color"] = (
                    ui.color_input(label="DNAscape theme", value=settings.theme_color, preview=True)
                    .props("dense stack-label")
                    .classes("dn-field dn-settings-theme-color")
                    .mark("settings-theme-color")
                )
                configure_color_picker(controls["theme_color"])
                controls["theme_color"].button.props('dense aria-label="Choose theme colour"')
                controls["control_font_size_px"] = (
                    ui.number(
                        label="Controls font size (px)",
                        value=settings.control_font_size_px,
                        min=MIN_CONTROL_FONT_SIZE_PX,
                        max=MAX_CONTROL_FONT_SIZE_PX,
                        step=1,
                        validation={
                            f"Enter a whole number from {MIN_CONTROL_FONT_SIZE_PX} "
                            f"to {MAX_CONTROL_FONT_SIZE_PX}.": lambda value: (
                                value is not None
                                and MIN_CONTROL_FONT_SIZE_PX <= value <= MAX_CONTROL_FONT_SIZE_PX
                                and float(value).is_integer()
                            ),
                        },
                    ).props("dense").classes("dn-field").mark("settings-control-font-size")
                )
                controls["preview_points"] = ui.number(
                    label="Preview points", value=settings.preview_points,
                    min=MIN_PREVIEW_POINTS, max=MAX_PREVIEW_POINTS, step=100,
                    validation={
                        f"Enter a whole number from {MIN_PREVIEW_POINTS} to {MAX_PREVIEW_POINTS:,}.": lambda value: (
                            value is not None and MIN_PREVIEW_POINTS <= value <= MAX_PREVIEW_POINTS
                            and float(value).is_integer()
                        ),
                    },
                ).props("dense").classes("dn-field").mark("settings-preview-points")
                field_hint(controls["preview_points"], "Maximum points shown per curve in the visible range.")
        with ui.column().classes("dn-settings-section"):
            ui.label("Files and exports").classes("dn-setting-group-title")
            with ui.element("div").classes("dn-settings-grid"):
                controls["plot_dpi"] = (
                    ui.number(label="Plot export DPI", value=settings.plot_dpi, min=72, max=384, step=24)
                    .props("dense").classes("dn-field").mark("settings-plot-dpi")
                )
                select("raw_compression", "Raw data compression", COMPRESSION_OPTIONS, "settings-raw-compression")
                select("result_name_style", "Result and file names", NAME_STYLE_OPTIONS, "settings-result-name-style")
                select("cached_file_format", "Cached file type", CACHE_FILE_FORMAT_OPTIONS, "settings-cached-file-format")
                select("cached_compression", "Cached compression", COMPRESSION_OPTIONS, "settings-cached-compression")
        with ui.column().classes("dn-settings-section").mark("settings-memory-section"):
            ui.label("Memory").classes("dn-setting-group-title")
            switch("automatic_memory_budget", "Automatic RAM budget", "settings-automatic-memory-budget")
            with ui.element("div").classes("dn-settings-grid"):
                controls["memory_limit_gib"] = ui.number(
                    label="Maximum RAM (GiB)", value=settings.memory_limit_gib,
                    min=MIN_MEMORY_LIMIT_GIB, max=MAX_MEMORY_LIMIT_GIB, step=0.5,
                    validation={
                        f"Enter a value from {MIN_MEMORY_LIMIT_GIB} to {MAX_MEMORY_LIMIT_GIB:,.0f}.": lambda value: (
                            value is not None and MIN_MEMORY_LIMIT_GIB <= value <= MAX_MEMORY_LIMIT_GIB
                        ),
                    },
                ).props("dense").classes("dn-field").mark("settings-memory-limit")
                controls["cache_memory_limit_mb"] = ui.number(
                    label="Cache allowance (MiB)", value=settings.cache_memory_limit_mb,
                    min=0, max=MAX_CACHE_MEMORY_LIMIT_MB, step=64,
                    validation={
                        f"Enter a whole number from 0 to {MAX_CACHE_MEMORY_LIMIT_MB:,}.": lambda value: (
                            value is not None and 0 <= value <= MAX_CACHE_MEMORY_LIMIT_MB
                            and float(value).is_integer()
                        ),
                    },
                ).props("dense").classes("dn-field").mark("settings-cache-memory-limit")
                controls["conversion_memory_limit_mb"] = (
                    ui.number(
                        label="Conversion limit (MiB)",
                        value=settings.conversion_memory_limit_mb,
                        min=DEFAULT_CONVERSION_MEMORY_LIMIT_MB,
                        max=MAX_CONVERSION_MEMORY_LIMIT_MB,
                        step=64,
                        validation={
                            f"Enter a whole number from {DEFAULT_CONVERSION_MEMORY_LIMIT_MB} "
                            f"to {MAX_CONVERSION_MEMORY_LIMIT_MB:,}.": lambda value: (
                                value is not None
                                and DEFAULT_CONVERSION_MEMORY_LIMIT_MB <= value <= MAX_CONVERSION_MEMORY_LIMIT_MB
                                and float(value).is_integer()
                            ),
                        },
                    ).props("dense").classes("dn-field").mark("settings-conversion-memory-limit")
                )
                field_hint(controls["conversion_memory_limit_mb"], "Working-memory budget for converting genomic tracks.")

            memory_summary = ui.label().classes("dn-settings-note").mark("settings-memory-status")
            ui.label(
                "Automatic uses up to half of system RAM. Turn it off to edit Maximum RAM, then click Apply. "
                "Available system RAM still limits jobs; increasing the budget does not add RAM."
                if not hosted() else
                "Online memory limits are managed by the server and still apply."
            ).classes("dn-settings-note")
            field_hint(controls["automatic_memory_budget"], "Set the app RAM budget automatically.")
            field_hint(controls["memory_limit_gib"], "App RAM cap, limited by available system RAM.")
            field_hint(controls["cache_memory_limit_mb"], "Maximum cached history per tab; 0 disables history.")

            def refresh_memory() -> None:
                automatic = bool(controls["automatic_memory_budget"].value)
                controls["memory_limit_gib"].set_enabled(not automatic and not hosted())
                controls["automatic_memory_budget"].set_enabled(not hosted())
                value = controls["memory_limit_gib"].value
                if automatic and (value is None or not MIN_MEMORY_LIMIT_GIB <= value <= MAX_MEMORY_LIMIT_GIB):
                    controls["memory_limit_gib"].set_value(settings.memory_limit_gib)
                    value = settings.memory_limit_gib
                if not automatic and (value is None or not MIN_MEMORY_LIMIT_GIB <= value <= MAX_MEMORY_LIMIT_GIB):
                    memory_summary.set_text("Enter a valid RAM budget.")
                    return
                status = (memory_status() if hosted() else
                          local_memory_status(MemoryPolicy(automatic, float(value or settings.memory_limit_gib))))
                if status is None:
                    memory_summary.set_text("RAM monitoring unavailable; install the app dependencies.")
                    return
                memory_summary.set_text(
                    f"Budget {status.limit / 1024**3:.2f} GiB"
                    f" \u00b7 Python {status.used / 1024**3:.2f} GiB"
                    + (f" \u00b7 System available {status.system_free / MIB:.0f} MiB"
                       if status.system_free is not None else "")
                    + f" \u00b7 Usable after headroom {status.available / MIB:.0f} MiB"
                )

            controls["automatic_memory_budget"].on_value_change(refresh_memory)
            controls["memory_limit_gib"].on_value_change(refresh_memory)
        with ui.column().classes("dn-settings-section").mark("settings-navigation-controls"):
            ui.label("Navigation controls").classes("dn-setting-group-title")
            with ui.element("dl").classes("dn-settings-navigation-help"):
                for shortcut, description in (
                    ("Drag", "Pan within the data limits."),
                    ("Left Ctrl + scroll", "Zoom in or out around the pointer."),
                    ("Left Ctrl + drag", "Select an X range, a heatmap box, or the smaller circular arc."),
                    ("Reset axes", "Use the reset arrows beside the axis limits in Plot settings."),
                    ("Hover and detail", "Guides → Hover toggles readouts. Zoom in to reveal more detail."),
                ):
                    with ui.element("dt"):
                        ui.label(shortcut)
                    with ui.element("dd"):
                        ui.label(description)
        editor = SettingsDialog(dialog, controls, _refresh_memory=refresh_memory)

        def apply() -> None:
            if not editor.has_changes:
                return
            dpi = controls["plot_dpi"].value
            if dpi is None or not 72 <= float(dpi) <= 384 or not float(dpi).is_integer():
                notify("Enter a whole DPI value from 72 to 384.", type="negative")
                return
            if not controls["conversion_memory_limit_mb"].validate():
                notify("Enter a valid conversion memory limit.", type="negative")
                return
            if not controls["automatic_memory_budget"].value and not controls["memory_limit_gib"].validate():
                notify("Enter a valid RAM budget.", type="negative")
                return
            if not controls["cache_memory_limit_mb"].validate():
                notify("Enter a valid cache allowance.", type="negative")
                return
            if not controls["control_font_size_px"].validate():
                notify("Enter a valid controls font size.", type="negative")
                return
            if not controls["preview_points"].validate():
                notify("Enter a valid preview point limit.", type="negative")
                return
            try:
                theme_color = normalize_theme_color(controls["theme_color"].value)
            except ValueError as exc:
                notify(str(exc), type="negative")
                return
            for key, control in controls.items():
                value = int(control.value) if key in {
                    "plot_dpi", "conversion_memory_limit_mb", "cache_memory_limit_mb", "control_font_size_px", "preview_points",
                } else float(control.value) if key == "memory_limit_gib" else theme_color if key == "theme_color" else control.value
                setattr(settings, key, value)
            editor.load(settings)
            on_apply()
            unsaved_dialog.close()
            dialog.close()

        with ui.row().classes("dn-dialog-actions dn-settings-actions"):
            ui.button("Restore defaults", icon=RESET_ICON, on_click=editor.restore_defaults).props(
                "flat no-caps"
            ).classes("dn-action-compact").mark("settings-restore-defaults")
            editor.apply_button = (
                ui.button("Apply", on_click=apply).props("no-caps")
                .classes("dn-action-primary dn-action-compact dn-settings-apply")
                .mark("settings-apply")
            )

    with (
        ui.dialog().mark("settings-unsaved-dialog") as unsaved_dialog,
        ui.card().classes("dn-settings-dialog dn-reset-dialog"),
    ):
        ui.label("Unapplied changes").classes("dn-panel-title")
        ui.label("Changes have been made but not applied.")

        def discard_changes() -> None:
            editor.load(get_export_settings())
            unsaved_dialog.close()
            dialog.close()

        with ui.row().classes("dn-dialog-actions dn-settings-unsaved-actions"):
            ui.button("Keep editing", on_click=unsaved_dialog.close).props(
                "flat no-caps"
            ).classes("dn-action-compact").mark("settings-keep-editing")
            ui.button("Discard changes", on_click=discard_changes).props(
                "flat no-caps"
            ).classes("dn-action-compact").mark("settings-discard-changes")
            ui.button("Apply", on_click=apply).props(
                "no-caps"
            ).classes("dn-action-primary dn-action-compact").mark("settings-unsaved-apply")

    # A persistent Quasar dialog emits shake for backdrop clicks and Escape,
    # allowing the draft to be checked before the dialog is dismissed.
    dialog.on("shake", request_close)
    for control in controls.values():
        control.on_value_change(editor.refresh_apply)
    editor.load(settings)
    return editor
