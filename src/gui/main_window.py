"""
Histone Archiver GUI - Main Window (v2)

Features:
- Drag-and-drop support (files AND folders)
- Folder compression with recursive file handling
- Compression mode selector
- Real-time progress bar
- Statistics display
"""

import os
import sys

# CRITICAL: Add CUDA DLL directories BEFORE importing any GPU-related modules
# On Windows, DLLs must be explicitly registered before loading CuPy/Numba
_CUDA_PATHS = [
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\nvvm\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\lib\x64",
]

for _cuda_path in _CUDA_PATHS:
    if os.path.exists(_cuda_path):
        try:
            os.add_dll_directory(_cuda_path)
        except (AttributeError, OSError):
            pass  # os.add_dll_directory not available on older Python or path issues

import threading
import tempfile
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Try to import tkinterdnd2 for drag-drop support
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False
    TkinterDnD = None

from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor

# Try to import GPU check
try:
    from gpu.memory import check_gpu_available
    GPU_CHECK_AVAILABLE = True
except ImportError:
    GPU_CHECK_AVAILABLE = False
    check_gpu_available = lambda: (False, "GPU modules not installed")


# ============================================================================
# THEME COLORS (Chromatin-inspired)
# ============================================================================

COLORS = {
    "bg_dark": "#0d1117",
    "bg_card": "#161b22",
    "bg_input": "#21262d",
    "border": "#30363d",
    "accent": "#2dd4bf",
    "accent_hover": "#5eead4",
    "accent_dim": "#134e4a",
    "euchromatin": "#22c55e",
    "nucleosome": "#eab308",
    "heterochromatin": "#ef4444",
    "text_primary": "#f0f6fc",
    "text_secondary": "#8b949e",
    "text_dim": "#484f58",
    "success": "#3fb950",
    "error": "#f85149",
}


def setup_styles():
    """Configure ttk styles."""
    style = ttk.Style()
    style.theme_use('clam')
    
    style.configure("Main.TFrame", background=COLORS["bg_dark"])
    style.configure("Card.TFrame", background=COLORS["bg_card"])
    
    style.configure("Title.TLabel", 
                   background=COLORS["bg_dark"],
                   foreground=COLORS["text_primary"],
                   font=("Segoe UI", 24, "bold"))
    
    style.configure("Subtitle.TLabel",
                   background=COLORS["bg_dark"],
                   foreground=COLORS["text_secondary"],
                   font=("Segoe UI", 11))
    
    style.configure("Card.TLabel",
                   background=COLORS["bg_card"],
                   foreground=COLORS["text_primary"],
                   font=("Segoe UI", 10))
    
    style.configure("CardTitle.TLabel",
                   background=COLORS["bg_card"],
                   foreground=COLORS["text_primary"],
                   font=("Segoe UI", 12, "bold"))
    
    style.configure("Stat.TLabel",
                   background=COLORS["bg_card"],
                   foreground=COLORS["accent"],
                   font=("Segoe UI", 18, "bold"))
    
    style.configure("StatLabel.TLabel",
                   background=COLORS["bg_card"],
                   foreground=COLORS["text_secondary"],
                   font=("Segoe UI", 9))
    
    style.configure("Accent.Horizontal.TProgressbar",
                   background=COLORS["accent"],
                   troughcolor=COLORS["accent_dim"])


# ============================================================================
# MAIN APPLICATION
# ============================================================================

class HistoneApp(TkinterDnD.Tk if DND_AVAILABLE else tk.Tk):
    """Main application window with drag-drop support."""
    
    def __init__(self):
        super().__init__()
        
        self.title("Histone Archiver")
        self.geometry("720x650")
        self.configure(bg=COLORS["bg_dark"])
        self.resizable(True, True)
        self.minsize(620, 550)
        
        # Try to set icon
        try:
            icon_path = os.path.join(os.path.dirname(__file__), '..', 'Histone_Logo.png')
            if os.path.exists(icon_path):
                icon = tk.PhotoImage(file=icon_path)
                self.iconphoto(True, icon)
        except Exception:
            pass
        
        setup_styles()
        
        # State
        self.selected_path = None  # Can be file or folder
        self.is_folder = False
        self.compression_mode = tk.StringVar(value="nucleosome")
        self.is_processing = False
        
        # Check GPU availability
        self._gpu_available = False
        self._check_gpu()
        
        self._build_ui()
        
        # Update GPU label after UI is built
        self._update_gpu_label()
    
    def _check_gpu(self):
        """Check if GPU is available."""
        try:
            available, error = check_gpu_available()
            self._gpu_available = available
            if not available and error:
                print(f"GPU not available: {error}")
        except Exception as e:
            print(f"GPU check failed: {e}")
            self._gpu_available = False
    
    def _update_gpu_label(self):
        """Update the GPU status label."""
        if self._gpu_available:
            self.gpu_label.config(text="⚡ GPU Mode", fg=COLORS["success"])
        else:
            self.gpu_label.config(text="⚡ CPU Mode", fg=COLORS["text_dim"])
    
    def _build_ui(self):
        """Build the main UI."""
        main = ttk.Frame(self, style="Main.TFrame", padding=30)
        main.pack(fill=tk.BOTH, expand=True)
        
        self._build_header(main)
        self._build_drop_zone(main)
        self._build_mode_selector(main)
        self._build_actions(main)
        self._build_progress(main)
        self._build_stats(main)
    
    def _build_header(self, parent):
        """Build header section."""
        header = ttk.Frame(parent, style="Main.TFrame")
        header.pack(fill=tk.X, pady=(0, 20))
        
        title = ttk.Label(header, text="🧬 Histone Archiver", style="Title.TLabel")
        title.pack(anchor=tk.W)
        
        subtitle = ttk.Label(header, text="Compression is in its genes! • Supports files AND folders", 
                            style="Subtitle.TLabel")
        subtitle.pack(anchor=tk.W)
    
    def _build_drop_zone(self, parent):
        """Build file/folder drop zone with drag-drop support."""
        card = tk.Frame(parent, bg=COLORS["bg_card"], 
                       highlightbackground=COLORS["border"],
                       highlightthickness=2)
        card.pack(fill=tk.X, pady=(0, 20))
        
        inner = ttk.Frame(card, style="Card.TFrame", padding=25)
        inner.pack(fill=tk.X)
        
        # Drop zone area
        self.drop_frame = tk.Frame(inner, bg=COLORS["bg_card"])
        self.drop_frame.pack(fill=tk.X)
        
        # Icon and text
        if DND_AVAILABLE:
            drop_text = "📁 Drag & drop files/folders here\nor click to select"
        else:
            drop_text = "📁 Click to select file or folder"
        
        self.drop_label = tk.Label(self.drop_frame, 
                                   text=drop_text,
                                   bg=COLORS["bg_card"],
                                   fg=COLORS["text_secondary"],
                                   font=("Segoe UI", 12),
                                   cursor="hand2")
        self.drop_label.pack(pady=15)
        self.drop_label.bind("<Button-1>", self._select_path)
        
        # Buttons for explicit selection
        btn_frame = tk.Frame(inner, bg=COLORS["bg_card"])
        btn_frame.pack(pady=(5, 10))
        
        self.file_btn = tk.Button(btn_frame, text="📄 Select File",
                                  bg=COLORS["bg_input"], fg=COLORS["text_primary"],
                                  font=("Segoe UI", 9), padx=15, pady=5,
                                  relief=tk.FLAT, cursor="hand2",
                                  command=self._select_file)
        self.file_btn.pack(side=tk.LEFT, padx=5)
        
        self.folder_btn = tk.Button(btn_frame, text="📁 Select Folder",
                                    bg=COLORS["bg_input"], fg=COLORS["text_primary"],
                                    font=("Segoe UI", 9), padx=15, pady=5,
                                    relief=tk.FLAT, cursor="hand2",
                                    command=self._select_folder)
        self.folder_btn.pack(side=tk.LEFT, padx=5)
        
        # Selected path display
        self.path_label = tk.Label(inner, text="",
                                   bg=COLORS["bg_card"],
                                   fg=COLORS["accent"],
                                   font=("Segoe UI", 10, "bold"),
                                   wraplength=600)
        self.path_label.pack()
        
        # Setup drag-drop if available
        if DND_AVAILABLE:
            self._setup_drag_drop(card)
            self._setup_drag_drop(inner)
            self._setup_drag_drop(self.drop_frame)
            self._setup_drag_drop(self.drop_label)
    
    def _setup_drag_drop(self, widget):
        """Setup drag-drop handlers for a widget."""
        widget.drop_target_register(DND_FILES)
        widget.dnd_bind('<<Drop>>', self._on_drop)
        widget.dnd_bind('<<DragEnter>>', self._on_drag_enter)
        widget.dnd_bind('<<DragLeave>>', self._on_drag_leave)
    
    def _on_drop(self, event):
        """Handle dropped files/folders."""
        path = event.data
        # Clean up path (remove curly braces if present)
        if path.startswith('{') and path.endswith('}'):
            path = path[1:-1]
        path = path.strip()
        
        if os.path.exists(path):
            self._set_selected_path(path)
    
    def _on_drag_enter(self, event):
        """Visual feedback when dragging over."""
        self.drop_label.config(fg=COLORS["accent"])
    
    def _on_drag_leave(self, event):
        """Reset visual feedback."""
        self.drop_label.config(fg=COLORS["text_secondary"])
    
    def _build_mode_selector(self, parent):
        """Build compression mode selector."""
        card = tk.Frame(parent, bg=COLORS["bg_card"],
                       highlightbackground=COLORS["border"],
                       highlightthickness=1)
        card.pack(fill=tk.X, pady=(0, 20))
        
        inner = ttk.Frame(card, style="Card.TFrame", padding=15)
        inner.pack(fill=tk.X)
        
        title = ttk.Label(inner, text="Compression Mode", style="CardTitle.TLabel")
        title.pack(anchor=tk.W, pady=(0, 10))
        
        modes_frame = ttk.Frame(inner, style="Card.TFrame")
        modes_frame.pack(fill=tk.X)
        
        modes = [
            ("🟢 Euchromatin", "euchromatin", "Fast", COLORS["euchromatin"]),
            ("🟡 Nucleosome", "nucleosome", "Balanced", COLORS["nucleosome"]),
            ("🔴 Heterochromatin", "heterochromatin", "Maximum", COLORS["heterochromatin"]),
        ]
        
        for label, value, desc, color in modes:
            btn_frame = tk.Frame(modes_frame, bg=COLORS["bg_card"])
            btn_frame.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)
            
            rb = tk.Radiobutton(btn_frame, text=label,
                               variable=self.compression_mode, value=value,
                               bg=COLORS["bg_card"], fg=COLORS["text_primary"],
                               selectcolor=COLORS["bg_input"],
                               activebackground=COLORS["bg_card"],
                               font=("Segoe UI", 10, "bold"),
                               indicatoron=0, padx=15, pady=8,
                               relief=tk.FLAT, borderwidth=0)
            rb.pack(fill=tk.X)
            
            tk.Label(btn_frame, text=desc, bg=COLORS["bg_card"],
                    fg=COLORS["text_dim"], font=("Segoe UI", 8)).pack()
    
    def _build_actions(self, parent):
        """Build action buttons."""
        actions = ttk.Frame(parent, style="Main.TFrame")
        actions.pack(fill=tk.X, pady=(0, 20))
        
        self.compress_btn = tk.Button(actions, text="📦 Compress",
                                      bg=COLORS["accent"], fg=COLORS["bg_dark"],
                                      font=("Segoe UI", 11, "bold"),
                                      padx=30, pady=10, relief=tk.FLAT,
                                      cursor="hand2", command=self._compress)
        self.compress_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.decompress_btn = tk.Button(actions, text="📂 Decompress",
                                        bg=COLORS["bg_input"], fg=COLORS["text_primary"],
                                        font=("Segoe UI", 11),
                                        padx=30, pady=10, relief=tk.FLAT,
                                        cursor="hand2", command=self._decompress)
        self.decompress_btn.pack(side=tk.LEFT)
        
        # GPU status indicator
        self.gpu_label = tk.Label(actions, text="⚡ CPU Mode",
                                  bg=COLORS["bg_dark"], fg=COLORS["text_dim"],
                                  font=("Segoe UI", 9))
        self.gpu_label.pack(side=tk.RIGHT)
    
    def _build_progress(self, parent):
        """Build progress section."""
        self.progress_frame = ttk.Frame(parent, style="Main.TFrame")
        self.progress_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.progress_label = tk.Label(self.progress_frame, text="Ready",
                                       bg=COLORS["bg_dark"],
                                       fg=COLORS["text_secondary"],
                                       font=("Segoe UI", 10))
        self.progress_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.progress_bar = ttk.Progressbar(self.progress_frame,
                                            style="Accent.Horizontal.TProgressbar",
                                            mode='determinate')
        self.progress_bar.pack(fill=tk.X)
    
    def _build_stats(self, parent):
        """Build statistics display."""
        self.stats_card = tk.Frame(parent, bg=COLORS["bg_card"],
                                   highlightbackground=COLORS["border"],
                                   highlightthickness=1)
        self.stats_card.pack(fill=tk.X)
        
        inner = ttk.Frame(self.stats_card, style="Card.TFrame", padding=15)
        inner.pack(fill=tk.X)
        
        ttk.Label(inner, text="Statistics", style="CardTitle.TLabel").pack(anchor=tk.W, pady=(0, 15))
        
        stats_frame = ttk.Frame(inner, style="Card.TFrame")
        stats_frame.pack(fill=tk.X)
        
        self.stat_ratio = self._create_stat(stats_frame, "Ratio", "-")
        self.stat_speed = self._create_stat(stats_frame, "Speed", "-")
        self.stat_original = self._create_stat(stats_frame, "Original", "-")
        self.stat_compressed = self._create_stat(stats_frame, "Output", "-")
    
    def _create_stat(self, parent, label, value):
        """Create stat widget."""
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)
        
        val = ttk.Label(frame, text=value, style="Stat.TLabel")
        val.pack()
        ttk.Label(frame, text=label, style="StatLabel.TLabel").pack()
        return val
    
    # ========================================================================
    # FILE/FOLDER SELECTION
    # ========================================================================
    
    def _select_path(self, event=None):
        """Show selection dialog."""
        self._select_file()
    
    def _select_file(self):
        """Select a file."""
        path = filedialog.askopenfilename(
            title="Select a file",
            filetypes=[("All files", "*.*"), ("Histone archives", "*.hst")]
        )
        if path:
            self._set_selected_path(path)
    
    def _select_folder(self):
        """Select a folder."""
        path = filedialog.askdirectory(title="Select a folder to compress")
        if path:
            self._set_selected_path(path)
    
    def _set_selected_path(self, path):
        """Set the selected path."""
        self.selected_path = path
        self.is_folder = os.path.isdir(path)
        
        name = os.path.basename(path)
        
        if self.is_folder:
            # Count files in folder
            file_count = sum(1 for _ in Path(path).rglob('*') if _.is_file())
            total_size = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
            self.path_label.config(text=f"📁 {name}/ ({file_count} files, {self._format_size(total_size)})")
            self.drop_label.config(text="📁 Folder selected!")
        else:
            size = os.path.getsize(path)
            self.path_label.config(text=f"📄 {name} ({self._format_size(size)})")
            self.drop_label.config(text="📄 File selected!")
    
    # ========================================================================
    # COMPRESSION/DECOMPRESSION
    # ========================================================================
    
    def _compress(self):
        """Start compression."""
        if not self.selected_path:
            messagebox.showwarning("No selection", "Please select a file or folder first!")
            return
        
        if self.selected_path.endswith('.hst'):
            messagebox.showwarning("Already compressed", "Use Decompress for .hst files.")
            return
        
        if self.is_folder:
            output_path = self.selected_path + ".hst"
        else:
            output_path = self.selected_path + ".hst"
        
        self._set_processing(True)
        self._reset_stats()
        
        thread = threading.Thread(target=self._do_compress, args=(output_path,))
        thread.daemon = True
        thread.start()
    
    def _do_compress(self, output_path):
        """Perform compression in background."""
        try:
            mode = self.compression_mode.get()
            emoji = {"euchromatin": "🟢", "nucleosome": "🟡", "heterochromatin": "🔴"}
            
            if self.is_folder:
                self._compress_folder(output_path, mode, emoji.get(mode, "🧬"))
            else:
                self._compress_file(output_path, mode, emoji.get(mode, "🧬"))
            
        except Exception as e:
            self.after(0, lambda: self._handle_error(str(e)))
    
    def _compress_file(self, output_path, mode, emoji):
        """Compress a single file."""
        self._update_progress(f"{emoji} Compressing with {mode.title()} mode...", 0)
        
        compressor = HistoneCompressor(mode=mode, use_gpu=self._gpu_available, progress=False)
        
        def callback(done, total):
            pct = (done / total) * 100
            self._update_progress(f"Compressing... {pct:.0f}%", pct)
        
        stats = compressor.compress_file(self.selected_path, output_path, 
                                         progress_callback=callback)
        self.after(0, lambda: self._compression_done(stats))
    
    def _compress_folder(self, output_path, mode, emoji):
        """Compress a folder by creating a temp archive first."""
        self._update_progress(f"{emoji} Preparing folder for compression...", 0)
        
        # Get all files
        folder_path = Path(self.selected_path)
        files = list(folder_path.rglob('*'))
        files = [f for f in files if f.is_file()]
        total_files = len(files)
        
        if total_files == 0:
            raise ValueError("Folder is empty!")
        
        # Create a temp combined file with folder structure info
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.hst_temp', delete=False) as tmp:
            tmp_path = tmp.name
            
            # Write folder manifest header
            manifest = []
            for i, file_path in enumerate(files):
                rel_path = file_path.relative_to(folder_path)
                file_size = file_path.stat().st_size
                manifest.append(f"{rel_path}|{file_size}")
                
                self._update_progress(
                    f"Scanning files... {i+1}/{total_files}", 
                    (i / total_files) * 20  # First 20% for scanning
                )
            
            # Write manifest
            manifest_bytes = "\n".join(manifest).encode('utf-8')
            tmp.write(len(manifest_bytes).to_bytes(4, 'little'))
            tmp.write(manifest_bytes)
            
            # Write all file contents
            for i, file_path in enumerate(files):
                self._update_progress(
                    f"Packing files... {i+1}/{total_files}",
                    20 + (i / total_files) * 30  # 20-50% for packing
                )
                with open(file_path, 'rb') as f:
                    tmp.write(f.read())
        
        # Now compress the temp file
        self._update_progress(f"{emoji} Compressing with {mode.title()} mode...", 50)
        
        compressor = HistoneCompressor(mode=mode, use_gpu=self._gpu_available, progress=False)
        
        def callback(done, total):
            pct = 50 + (done / total) * 50  # 50-100% for compression
            self._update_progress(f"Compressing... {pct:.0f}%", pct)
        
        stats = compressor.compress_file(tmp_path, output_path, progress_callback=callback)
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        self.after(0, lambda: self._compression_done(stats, is_folder=True))
    
    def _compression_done(self, stats, is_folder=False):
        """Handle compression completion."""
        self._set_processing(False)
        
        type_str = "Folder" if is_folder else "File"
        self._update_progress(f"✅ {type_str} compression complete!", 100)
        
        self.stat_ratio.config(text=f"{stats.compression_ratio:.1f}x")
        self.stat_speed.config(text=f"{stats.throughput:.1f} MB/s")
        self.stat_original.config(text=self._format_size(stats.original_size))
        self.stat_compressed.config(text=self._format_size(stats.compressed_size))
        
        messagebox.showinfo("Success", 
                           f"Compression complete!\n\n"
                           f"Ratio: {stats.compression_ratio:.2f}x\n"
                           f"Time: {stats.elapsed_time:.1f}s")
    
    def _decompress(self):
        """Start decompression."""
        if not self.selected_path:
            messagebox.showwarning("No file", "Please select a .hst file!")
            return
        
        if not self.selected_path.endswith('.hst'):
            messagebox.showwarning("Not an archive", "Please select a .hst file.")
            return
        
        output_path = self.selected_path[:-4]
        
        self._set_processing(True)
        self._reset_stats()
        
        thread = threading.Thread(target=self._do_decompress, args=(output_path,))
        thread.daemon = True
        thread.start()
    
    def _do_decompress(self, output_path):
        """Perform decompression."""
        try:
            self._update_progress("🧬 Decompressing...", 0)
            
            decompressor = HistoneDecompressor(progress=False)
            
            # First decompress to a temp file
            temp_output = output_path + ".tmp"
            
            def callback(done, total):
                pct = (done / total) * 50  # First 50% for decompression
                self._update_progress(f"Decompressing... {pct:.0f}%", pct)
            
            stats = decompressor.decompress_file(self.selected_path, temp_output,
                                                  progress_callback=callback)
            
            # Now check if it's a folder archive by reading the manifest header
            self._update_progress("Checking archive type...", 55)
            
            is_folder_archive = False
            try:
                with open(temp_output, 'rb') as f:
                    # Read manifest size (4 bytes, little-endian)
                    size_bytes = f.read(4)
                    if len(size_bytes) == 4:
                        manifest_size = int.from_bytes(size_bytes, 'little')
                        
                        # Sanity check: manifest should be reasonable size
                        if 0 < manifest_size < 1024 * 1024:  # Less than 1MB manifest
                            manifest_bytes = f.read(manifest_size)
                            if len(manifest_bytes) == manifest_size:
                                try:
                                    manifest_str = manifest_bytes.decode('utf-8')
                                    lines = manifest_str.strip().split('\n')
                                    # Check if all lines match "path|size" format
                                    if all('|' in line for line in lines):
                                        is_folder_archive = True
                                except UnicodeDecodeError:
                                    pass
            except Exception:
                pass
            
            if is_folder_archive:
                # Extract folder archive
                self._extract_folder_archive(temp_output, output_path, stats)
            else:
                # Just rename the temp file
                if os.path.exists(output_path):
                    os.remove(output_path)
                os.rename(temp_output, output_path)
                self.after(0, lambda: self._decompression_done(stats, output_path))
            
        except Exception as e:
            # Clean up temp file if it exists
            try:
                if os.path.exists(output_path + ".tmp"):
                    os.remove(output_path + ".tmp")
            except:
                pass
            self.after(0, lambda: self._handle_error(str(e)))
    
    def _extract_folder_archive(self, temp_file, folder_path, stats):
        """Extract a folder archive to a directory."""
        try:
            self._update_progress("Extracting folder contents...", 60)
            
            with open(temp_file, 'rb') as f:
                # Read manifest
                manifest_size = int.from_bytes(f.read(4), 'little')
                manifest_str = f.read(manifest_size).decode('utf-8')
                
                # Parse manifest: "relative_path|size" per line
                entries = []
                for line in manifest_str.strip().split('\n'):
                    if '|' in line:
                        rel_path, size_str = line.rsplit('|', 1)
                        entries.append((rel_path, int(size_str)))
                
                total_files = len(entries)
                
                # Create output folder
                if os.path.exists(folder_path):
                    shutil.rmtree(folder_path)
                os.makedirs(folder_path, exist_ok=True)
                
                # Extract each file
                for i, (rel_path, file_size) in enumerate(entries):
                    self._update_progress(
                        f"Extracting files... {i+1}/{total_files}",
                        60 + (i / total_files) * 40
                    )
                    
                    # Normalize path separators for Windows
                    rel_path = rel_path.replace('/', os.sep).replace('\\', os.sep)
                    
                    # Create full path
                    full_path = os.path.join(folder_path, rel_path)
                    
                    # Create parent directories if needed
                    parent_dir = os.path.dirname(full_path)
                    if parent_dir and not os.path.exists(parent_dir):
                        os.makedirs(parent_dir, exist_ok=True)
                    
                    # Read and write file content
                    content = f.read(file_size)
                    with open(full_path, 'wb') as out:
                        out.write(content)
            
            # Clean up temp file
            os.remove(temp_file)
            
            self.after(0, lambda: self._decompression_done(stats, folder_path, is_folder=True))
            
        except Exception as e:
            raise ValueError(f"Failed to extract folder: {e}")
    
    def _decompression_done(self, stats, output_path, is_folder=False):
        """Handle decompression completion."""
        self._set_processing(False)
        
        type_str = "Folder" if is_folder else "File"
        self._update_progress(f"✅ {type_str} decompression complete!", 100)
        
        self.stat_speed.config(text=f"{stats.throughput:.1f} MB/s")
        self.stat_original.config(text=self._format_size(stats.original_size))
        self.stat_compressed.config(text=self._format_size(stats.compressed_size))
        
        messagebox.showinfo("Success", 
                           f"Decompression complete!\n\n"
                           f"Output: {os.path.basename(output_path)}\n"
                           f"Time: {stats.elapsed_time:.1f}s")
    
    def _handle_error(self, error):
        """Handle errors."""
        self._set_processing(False)
        self._update_progress("❌ Error", 0)
        messagebox.showerror("Error", str(error))
    
    # ========================================================================
    # HELPERS
    # ========================================================================
    
    def _set_processing(self, processing):
        """Enable/disable UI during processing."""
        self.is_processing = processing
        state = tk.DISABLED if processing else tk.NORMAL
        self.compress_btn.config(state=state)
        self.decompress_btn.config(state=state)
        self.file_btn.config(state=state)
        self.folder_btn.config(state=state)
    
    def _update_progress(self, text, value):
        """Update progress display."""
        def update():
            self.progress_label.config(text=text)
            self.progress_bar['value'] = value
        self.after(0, update)
    
    def _reset_stats(self):
        """Reset stats display."""
        for stat in [self.stat_ratio, self.stat_speed, self.stat_original, self.stat_compressed]:
            stat.config(text="-")
    
    def _format_size(self, size):
        """Format size."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"


def main():
    """Launch Histone GUI."""
    app = HistoneApp()
    app.mainloop()


if __name__ == "__main__":
    main()
