"""
GUI Application for Image Panorama Stitching
Interactive interface to select images, stitch them, and view results

Installation:
pip install opencv-python opencv-contrib-python numpy Pillow

Usage:
python panorama_gui.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import threading
import cv2

# Import the stitching functions from stitch_sift_panorama
from stitch_sift_panorama import (
    detect_sift_features,
    match_features,
    estimate_homography,
    warp_and_stitch,
    stitch_images,
    crop_black_borders
)


class PanoramaStitcherGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Panorama Stitcher - SIFT")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2b2b2b')
        
        # Variables
        self.image_paths = []
        self.images = []
        self.panorama = None
        self.panorama_original = None  # Store original size
        self.processing = False
        self.display_mode = 'fit'  # 'fit' or '100%'
        self.canvas_size = (800, 600)  # Default size
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_frame = tk.Frame(self.root, bg='#2b2b2b')
        title_frame.pack(fill='x', padx=20, pady=10)
        
        title_label = tk.Label(
            title_frame,
            text="🖼️ Panorama Stitcher",
            font=('Arial', 24, 'bold'),
            bg='#2b2b2b',
            fg='#ffffff'
        )
        title_label.pack()
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Controls
        left_panel = tk.Frame(main_frame, bg='#3c3c3c', width=300)
        left_panel.pack(side='left', fill='y', padx=(0, 10))
        left_panel.pack_propagate(False)
        
        self.setup_left_panel(left_panel)
        
        # Right panel - Image display
        right_panel = tk.Frame(main_frame, bg='#3c3c3c')
        right_panel.pack(side='right', fill='both', expand=True)
        
        self.setup_right_panel(right_panel)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg='#1e1e1e',
            fg='#00ff00',
            font=('Arial', 10),
            anchor='w',
            padx=10,
            pady=5
        )
        status_bar.pack(fill='x', side='bottom')
    
    def setup_left_panel(self, panel):
        """Setup left control panel"""
        # Add images button
        btn_add = tk.Button(
            panel,
            text="📁 Add Images",
            command=self.add_images,
            bg='#0078d4',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20,
            pady=10,
            relief='flat',
            cursor='hand2'
        )
        btn_add.pack(fill='x', padx=10, pady=(10, 5))
        
        # Clear button
        btn_clear = tk.Button(
            panel,
            text="🗑️ Clear All",
            command=self.clear_images,
            bg='#d13438',
            fg='white',
            font=('Arial', 11),
            padx=20,
            pady=8,
            relief='flat',
            cursor='hand2'
        )
        btn_clear.pack(fill='x', padx=10, pady=5)
        
        # Image list
        list_label = tk.Label(
            panel,
            text="Selected Images:",
            bg='#3c3c3c',
            fg='#ffffff',
            font=('Arial', 11, 'bold')
        )
        list_label.pack(padx=10, pady=(15, 5), anchor='w')
        
        # Listbox with scrollbar
        list_frame = tk.Frame(panel, bg='#3c3c3c')
        list_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side='right', fill='y')
        
        self.image_listbox = tk.Listbox(
            list_frame,
            bg='#2b2b2b',
            fg='#ffffff',
            font=('Arial', 10),
            selectmode='single',
            yscrollcommand=scrollbar.set,
            relief='flat',
            highlightthickness=0
        )
        self.image_listbox.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.image_listbox.yview)
        
        # Stitch button
        btn_stitch = tk.Button(
            panel,
            text="🔗 Stitch Images",
            command=self.stitch_panorama,
            bg='#16c60c',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20,
            pady=12,
            relief='flat',
            cursor='hand2'
        )
        btn_stitch.pack(fill='x', padx=10, pady=(10, 5))
        
        # Save button
        btn_save = tk.Button(
            panel,
            text="💾 Save Panorama",
            command=self.save_panorama,
            bg='#0099bc',
            fg='white',
            font=('Arial', 11),
            padx=20,
            pady=10,
            relief='flat',
            cursor='hand2'
        )
        btn_save.pack(fill='x', padx=10, pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            panel,
            mode='indeterminate',
            length=200
        )
        self.progress.pack(fill='x', padx=10, pady=(15, 10))
    
    def setup_right_panel(self, panel):
        """Setup right display panel"""
        # Canvas for image display
        canvas_frame = tk.Frame(panel, bg='#2b2b2b')
        canvas_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Title with zoom controls
        title_frame = tk.Frame(canvas_frame, bg='#2b2b2b')
        title_frame.pack(fill='x', pady=(0, 10))
        
        canvas_title = tk.Label(
            title_frame,
            text="Panorama Preview",
            bg='#2b2b2b',
            fg='#ffffff',
            font=('Arial', 14, 'bold')
        )
        canvas_title.pack(side='left')
        
        # Zoom buttons
        zoom_frame = tk.Frame(title_frame, bg='#2b2b2b')
        zoom_frame.pack(side='right')
        
        btn_fit = tk.Button(
            zoom_frame,
            text="🔍 Fit to Window",
            command=self.fit_to_window,
            bg='#4a4a4a',
            fg='white',
            font=('Arial', 9),
            padx=10,
            pady=5,
            relief='flat',
            cursor='hand2'
        )
        btn_fit.pack(side='left', padx=2)
        
        btn_100 = tk.Button(
            zoom_frame,
            text="100%",
            command=self.zoom_100,
            bg='#4a4a4a',
            fg='white',
            font=('Arial', 9),
            padx=10,
            pady=5,
            relief='flat',
            cursor='hand2'
        )
        btn_100.pack(side='left', padx=2)
        
        # Canvas container
        canvas_container = tk.Frame(canvas_frame, bg='#1e1e1e')
        canvas_container.pack(fill='both', expand=True)
        
        # Label to display image (no scrollbars)
        self.image_label = tk.Label(
            canvas_container,
            bg='#1e1e1e',
            text="No panorama yet\nAdd images and click 'Stitch Images'",
            fg='#666666',
            font=('Arial', 14),
            justify='center'
        )
        self.image_label.pack(fill='both', expand=True)
        
        # Bind resize event
        canvas_container.bind('<Configure>', self.on_canvas_resize)
    
    def add_images(self):
        """Add images to stitch"""
        files = filedialog.askopenfilenames(
            title="Select Images",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if files:
            self.image_paths.extend(files)
            self.update_image_list()
            self.status_var.set(f"Added {len(files)} image(s)")
    
    def clear_images(self):
        """Clear all images"""
        self.image_paths = []
        self.images = []
        self.panorama = None
        self.panorama_original = None
        self.image_listbox.delete(0, tk.END)
        
        # Reset label
        self.image_label.config(
            image='',
            text="No panorama yet\nAdd images and click 'Stitch Images'",
            fg='#666666'
        )
        self.status_var.set("Cleared all images")
    
    def update_image_list(self):
        """Update the listbox with image names"""
        self.image_listbox.delete(0, tk.END)
        for path in self.image_paths:
            filename = Path(path).name
            self.image_listbox.insert(tk.END, f"  {filename}")
    
    def stitch_panorama(self):
        """Start stitching process in a separate thread"""
        if len(self.image_paths) < 2:
            messagebox.showwarning(
                "Not Enough Images",
                "Please add at least 2 images to stitch"
            )
            return
        
        if self.processing:
            messagebox.showinfo("Processing", "Already processing images")
            return
        
        # Start processing in thread
        thread = threading.Thread(target=self.process_stitching)
        thread.daemon = True
        thread.start()
    
    def process_stitching(self):
        """Process stitching (runs in separate thread)"""
        self.processing = True
        self.root.after(0, self.progress.start)
        self.root.after(0, lambda: self.status_var.set("Loading images..."))
        
        try:
            # Load images
            self.images = []
            for path in self.image_paths:
                img = cv2.imread(path)
                if img is not None:
                    self.images.append(img)
            
            if len(self.images) < 2:
                raise Exception("Could not load enough valid images")
            
            self.root.after(0, lambda: self.status_var.set("Stitching images..."))
            
            # Stitch using imported function
            self.panorama = stitch_images(self.images)
            
            if self.panorama is not None:
                # Crop black borders using imported function
                self.root.after(0, lambda: self.status_var.set("Cropping borders..."))
                self.panorama = crop_black_borders(self.panorama)
                self.panorama_original = self.panorama.copy()
                
                # Display
                self.root.after(0, self.display_panorama)
                self.root.after(0, lambda: self.status_var.set("✓ Stitching completed successfully!"))
            else:
                raise Exception("Failed to stitch images")
                
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Stitching failed:\n{str(e)}"))
            self.root.after(0, lambda: self.status_var.set("✗ Stitching failed"))
        
        finally:
            self.processing = False
            self.root.after(0, self.progress.stop)
    
    def display_panorama(self, mode=None):
        """Display the panorama on label without scrollbars"""
        if self.panorama_original is None:
            return
        
        if mode:
            self.display_mode = mode
        
        # Convert BGR to RGB
        panorama_rgb = cv2.cvtColor(self.panorama_original, cv2.COLOR_BGR2RGB)
        
        h_orig, w_orig = panorama_rgb.shape[:2]
        
        if self.display_mode == 'fit':
            # Fit to current canvas size
            canvas_w, canvas_h = self.canvas_size
            
            # Calculate scaling to fit
            scale_w = canvas_w / w_orig
            scale_h = canvas_h / h_orig
            scale = min(scale_w, scale_h, 1.0)  # Don't upscale
            
            new_w = int(w_orig * scale)
            new_h = int(h_orig * scale)
            
            if scale < 1.0:
                panorama_rgb = cv2.resize(panorama_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(panorama_rgb)
        
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(pil_image)
        
        # Display on label
        self.image_label.config(image=self.photo, text='')
    
    def fit_to_window(self):
        """Fit panorama to window"""
        self.display_mode = 'fit'
        self.display_panorama('fit')
    
    def zoom_100(self):
        """Display panorama at 100% size"""
        self.display_mode = '100%'
        self.display_panorama('100%')
    
    def on_canvas_resize(self, event):
        """Handle canvas resize event"""
        self.canvas_size = (event.width, event.height)
        if self.display_mode == 'fit' and self.panorama_original is not None:
            self.display_panorama()
    
    def save_panorama(self):
        """Save the panorama to file"""
        if self.panorama_original is None:
            messagebox.showwarning("No Panorama", "Please stitch images first")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save Panorama",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG files", "*.jpg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.panorama_original)
            messagebox.showinfo("Success", f"Panorama saved to:\n{file_path}")
            self.status_var.set(f"✓ Saved to {Path(file_path).name}")


def main():
    root = tk.Tk()
    app = PanoramaStitcherGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()