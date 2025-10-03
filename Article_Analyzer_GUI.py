import tkinter as tk
from tkinter import messagebox
from tkinter import scrolledtext
import nltk 
import ssl
from newspaper import Article, ArticleException
from textblob import TextBlob
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

# --- 1. Initial Setup and Dependencies ---

# Fix for potential SSL certificate errors when downloading articles
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download NLTK dependency if needed
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading 'punkt' tokenizer...")
    nltk.download("punkt")
    print("Download complete.")

# --- 2. Main Application Class ---

class ArticleAnalyzerApp:
    """A colorful GUI application for article analysis and sentiment analysis."""

    def __init__(self, master):
        self.master = master
        self.master.title("📰 AI-Powered Article Analyzer")
        # Ensure the window is responsive and starts at a good size
        self.master.geometry("1100x750")
        self.master.minsize(800, 600)
        
        # Internal state to hold the analyzed article text/summary
        self.article_text = ""
        
        # Configure layout (two main columns)
        self.master.grid_columnconfigure(0, weight=1)
        self.master.grid_columnconfigure(1, weight=1)
        self.master.grid_rowconfigure(2, weight=1) # Allow results area to expand

        # --- Top Section: URL Input ---
        
        input_frame = ttk.Frame(master, padding=15)
        input_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        
        ttk.Label(input_frame, text="Enter Article URL:", font=('Inter', 14, 'bold')).pack(padx=10, pady=(0, 5), anchor="w")
        
        self.url_var = tk.StringVar(value="https://www.dawn.com/news/1945779/pakistan-wavers-after-gaza-deal-draft-changed") # Default URL from prompt
        self.url_entry = ttk.Entry(input_frame, textvariable=self.url_var, font=('Inter', 12), width=80)
        self.url_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        self.analyze_button = ttk.Button(
            input_frame, 
            text="Analyze Article", 
            command=self.analyze_article, 
            bootstyle="success-outline", # Green outline style
            padding=10
        )
        self.analyze_button.pack(side=tk.LEFT, padx=10)

        # --- Middle Section: Article Metadata ---
        
        meta_frame = ttk.Frame(master, padding=(15, 0))
        meta_frame.grid(row=1, column=0, columnspan=2, sticky="ew")
        meta_frame.grid_columnconfigure(0, weight=1)
        meta_frame.grid_columnconfigure(1, weight=1)
        
        # Metadata fields
        self.title_label = self._create_metadata_label(meta_frame, "Title:", 0)
        self.authors_label = self._create_metadata_label(meta_frame, "Authors:", 1)
        self.date_label = self._create_metadata_label(meta_frame, "Date:", 2)
        
        # --- Main Results Area (Row 2) ---

        # Left Column: Summary Output
        left_panel = ttk.LabelFrame(master, text="Article Summary", padding=15, bootstyle="primary")
        left_panel.grid(row=2, column=0, sticky="nsew", padx=(15, 7), pady=(5, 15))
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        self.summary_text = scrolledtext.ScrolledText(
            left_panel, 
            wrap=tk.WORD, 
            height=15, 
            font=('Inter', 10),
            padx=10, 
            pady=10
        )
        self.summary_text.grid(row=0, column=0, sticky="nsew")
        
        # Right Column: Sentiment Analysis
        right_panel = ttk.Frame(master, padding=(7, 5, 15, 15))
        right_panel.grid(row=2, column=1, sticky="nsew")
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)
        
        # 2a. Article Sentiment Display
        article_sentiment_frame = ttk.LabelFrame(right_panel, text="Article Sentiment", padding=15, bootstyle="info")
        article_sentiment_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        
        ttk.Label(article_sentiment_frame, text="Sentiment:", font=('Inter', 12, 'bold')).pack(anchor="w", pady=(0, 5))
        self.sentiment_result_label = ttk.Label(
            article_sentiment_frame, 
            text="Run analysis to determine article tone.", 
            font=('Inter', 16, 'bold'),
            bootstyle="default"
        )
        self.sentiment_result_label.pack(anchor="w", fill=tk.X)
        
        ttk.Label(article_sentiment_frame, text="Polarity Score:", font=('Inter', 10, 'italic')).pack(anchor="w", pady=(5, 0))
        self.polarity_score_label = ttk.Label(
            article_sentiment_frame, 
            text="0.00 (Scale: -1.0 to 1.0)", 
            font=('Inter', 12)
        )
        self.polarity_score_label.pack(anchor="w", fill=tk.X)


        # 2b. Custom Sentiment Input
        custom_sentiment_frame = ttk.LabelFrame(right_panel, text="Custom Sentiment Analysis", padding=15, bootstyle="secondary")
        custom_sentiment_frame.grid(row=1, column=0, sticky="nsew")
        custom_sentiment_frame.grid_rowconfigure(2, weight=1)
        custom_sentiment_frame.grid_columnconfigure(0, weight=1)

        ttk.Label(custom_sentiment_frame, text="Analyze your own text:", font=('Inter', 12, 'bold')).grid(row=0, column=0, sticky="w", pady=(0, 5))
        
        self.custom_text_area = scrolledtext.ScrolledText(
            custom_sentiment_frame, 
            wrap=tk.WORD, 
            height=5, 
            font=('Inter', 10),
            padx=5, 
            pady=5
        )
        self.custom_text_area.grid(row=1, column=0, sticky="nsew", pady=(5, 10))
        self.custom_text_area.insert(tk.END, "i am suffering") # Default text from prompt

        analyze_custom_btn = ttk.Button(
            custom_sentiment_frame, 
            text="Analyze Text Sentiment", 
            command=self.analyze_custom_sentiment, 
            bootstyle="secondary"
        )
        analyze_custom_btn.grid(row=2, column=0, sticky="sw", pady=(10, 0))
        
        self.custom_sentiment_result_label = ttk.Label(
            custom_sentiment_frame, 
            text="Result: Neutral (0.00)", 
            font=('Inter', 12, 'bold'),
            bootstyle="default"
        )
        self.custom_sentiment_result_label.grid(row=3, column=0, sticky="w", pady=(5, 0))


    def _create_metadata_label(self, parent, prefix, col_index):
        """Helper to create and place metadata labels in the layout."""
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=col_index, padx=10, pady=10, sticky="ew")
        frame.grid_columnconfigure(1, weight=1)
        
        ttk.Label(frame, text=prefix, font=('Inter', 12, 'bold'), bootstyle="primary").grid(row=0, column=0, sticky="w")
        
        value_label = ttk.Label(frame, text="-", font=('Inter', 12))
        value_label.grid(row=0, column=1, sticky="w")
        return value_label

    def update_sentiment_display(self, polarity, target_label, target_score_label=None):
        """Updates a sentiment display label with color coding."""
        
        # Determine sentiment category
        if polarity > 0.1:
            sentiment_category = "Positive"
            style = "success"
        elif polarity < -0.1:
            sentiment_category = "Negative"
            style = "danger"
        else:
            sentiment_category = "Neutral"
            style = "warning" # Use warning color for neutral
        
        # Update main sentiment label
        target_label.config(text=sentiment_category, bootstyle=style)

        # Update score label if provided
        if target_score_label:
            target_score_label.config(text=f"{polarity:.2f} (Scale: -1.0 to 1.0)")


    def analyze_custom_sentiment(self):
        """Performs sentiment analysis on the custom text input."""
        custom_text = self.custom_text_area.get("1.0", tk.END).strip()
        
        if not custom_text:
            messagebox.showerror("Error", "Please enter text for custom sentiment analysis.")
            return

        try:
            analysis = TextBlob(custom_text)
            polarity = analysis.polarity
            
            # Update custom result display
            if polarity > 0.1:
                sentiment_category = "Positive"
                style = "success"
            elif polarity < -0.1:
                sentiment_category = "Negative"
                style = "danger"
            else:
                sentiment_category = "Neutral"
                style = "warning"

            self.custom_sentiment_result_label.config(
                text=f"Result: {sentiment_category} ({polarity:.2f})",
                bootstyle=style
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to perform custom sentiment analysis: {e}")


    def analyze_article(self):
        """Downloads, parses, summarizes, and analyzes the article sentiment."""
        url = self.url_var.get().strip()
        
        if not url:
            messagebox.showerror("Error", "Please enter a valid URL.")
            return

        # Clear previous results
        self.summary_text.delete("1.0", tk.END)
        self.title_label.config(text="-")
        self.authors_label.config(text="-")
        self.date_label.config(text="-")
        self.sentiment_result_label.config(text="Analyzing...", bootstyle="default")
        self.polarity_score_label.config(text="0.00")
        self.article_text = ""
        
        self.analyze_button.config(text="Analyzing...", state=tk.DISABLED)
        self.master.update_idletasks() # Force GUI update

        try:
            # 1. Download and Parse
            article = Article(url)
            article.download()
            article.parse()
            
            # 2. NLP (Summary and Keywords)
            article.nlp()
            
            # 3. Extract and Display Metadata
            title = article.title if article.title else "N/A"
            authors = ", ".join(article.authors) if article.authors else "N/A"
            date = str(article.publish_date) if article.publish_date else "N/A"
            summary = article.summary if article.summary else "Could not generate summary. Displaying full text."
            
            # Use full text for sentiment if summary fails or is too short
            self.article_text = summary if len(summary) > 50 else article.text

            self.title_label.config(text=title)
            self.authors_label.config(text=authors)
            self.date_label.config(text=date)
            
            # 4. Display Summary/Text
            self.summary_text.insert(tk.END, summary)
            
            # 5. Sentiment Analysis (on the full article text/summary)
            if self.article_text:
                analysis = TextBlob(self.article_text)
                polarity = analysis.polarity
                self.update_sentiment_display(polarity, self.sentiment_result_label, self.polarity_score_label)
            else:
                self.sentiment_result_label.config(text="No content found for analysis.", bootstyle="warning")

        except ArticleException as e:
            messagebox.showerror("Network/Parse Error", f"Failed to process the article. Please check the URL and network connection.\nError: {e}")
            self.sentiment_result_label.config(text="Error", bootstyle="danger")
        except Exception as e:
            messagebox.showerror("Error", f"An unexpected error occurred: {e}")
            self.sentiment_result_label.config(text="Error", bootstyle="danger")
        finally:
            self.analyze_button.config(text="Analyze Article", state=tk.NORMAL)


# --- 3. Run the Application ---

if __name__ == "__main__":
    # Initialize the themed Tkinter application
    # Using 'superhero' theme for a beautiful dark interface
    root = ttk.Window(themename="superhero") 
    app = ArticleAnalyzerApp(root)
    root.mainloop()
