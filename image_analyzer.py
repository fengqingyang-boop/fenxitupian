import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import threading

class ImageAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("智能图片分析器")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        self.model = None
        self.processor = None
        self.current_image_path = None
        self.current_image = None
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        self.title_label = tk.Label(
            self.root, 
            text="智能图片分析器", 
            font=("Arial", 20, "bold")
        )
        self.title_label.pack(pady=20)
        
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        self.left_frame = tk.Frame(self.main_frame)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.right_frame = tk.Frame(self.main_frame)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.image_label = tk.Label(
            self.left_frame, 
            text="请上传一张图片",
            font=("Arial", 14),
            bg="#f0f0f0",
            width=40,
            height=20)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        self.upload_btn = tk.Button(
            self.left_frame,
            text="上传图片",
            font=("Arial", 14),
            command=self.upload_image,
            bg="#4CAF50",
            fg="white",
            padx=20,
            pady=10)
        self.upload_btn.pack(pady=20)
        
        self.analyze_btn = tk.Button(
            self.left_frame,
            text="分析图片",
            font=("Arial", 14),
            command=self.analyze_image_thread,
            bg="#2196F3",
            fg="white",
            padx=20,
            pady=10,
            state=tk.DISABLED)
        self.analyze_btn.pack(pady=10)
        
        self.result_label = tk.Label(
            self.right_frame,
            text="分析结果",
            font=("Arial", 16, "bold"))
        self.result_label.pack(pady=10)
        
        self.result_text = tk.Text(
            self.right_frame,
            font=("Arial", 12),
            wrap=tk.WORD,
            width=40,
            height=20,
            bg="#f9f9f9",
            padx=10,
            pady=10)
        self.result_text.pack(fill=tk.BOTH, expand=True)
        self.result_text.config(state=tk.DISABLED)
        
        self.status_label = tk.Label(
            self.root,
            text="就绪",
            font=("Arial", 10),
            fg="gray")
        self.status_label.pack(side=tk.BOTTOM, pady=10)
    
    def load_model(self):
        self.status_label.config(text="正在加载AI模型，请稍候...")
        self.root.update()
        
        try:
            model_name = "Salesforce/blip-image-captioning-base"
            self.processor = BlipProcessor.from_pretrained(model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(model_name)
            
            self.status_label.config(text="模型加载完成，准备就绪")
        except Exception as e:
            self.status_label.config(text=f"模型加载失败: {str(e)}")
            messagebox.showerror("错误", f"模型加载失败: {str(e)}")
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            try:
                self.current_image_path = file_path
                self.current_image = Image.open(file_path).convert('RGB')
                
                display_image = self.current_image.copy()
                display_image.thumbnail((400, 400))
                photo = ImageTk.PhotoImage(display_image)
                
                self.image_label.config(image=photo, text="")
                self.image_label.image = photo
                
                self.analyze_btn.config(state=tk.NORMAL)
                self.result_text.config(state=tk.NORMAL)
                self.result_text.delete(1.0, tk.END)
                self.result_text.config(state=tk.DISABLED)
                
                self.status_label.config(text=f"已加载图片: {file_path.split('/')[-1]}")
            except Exception as e:
                messagebox.showerror("错误", f"无法加载图片: {str(e)}")
    
    def analyze_image_thread(self):
        if self.current_image is None:
            messagebox.showwarning("警告", "请先上传一张图片")
            return
        
        self.analyze_btn.config(state=tk.DISABLED)
        self.status_label.config(text="正在分析图片，请稍候...")
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "正在分析图片...\n")
        self.result_text.config(state=tk.DISABLED)
        self.root.update()
        
        thread = threading.Thread(target=self.analyze_image)
        thread.start()
    
    def analyze_image(self):
        try:
            inputs = self.processor(self.current_image, return_tensors="pt")
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=100,
                    num_beams=5,
                    early_stopping=True,
                    do_sample=True,
                    temperature=0.7
                )
            
            description = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            self.root.after(0, self.show_result, description)
        except Exception as e:
            self.root.after(0, self.show_error, str(e))
    
    def show_result(self, description):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        
        result = f"图片描述：\n"
        result += "-" * 40 + "\n\n"
        result += f"{description.capitalize()}\n\n"
        
        result += "\n" + "-" * 40 + "\n"
        result += "\n详细分析：\n\n"
        
        description_lower = description.lower()
        
        if any(word in description_lower for word in ['person', 'people', 'man', 'woman', 'child', 'girl', 'boy']):
            result += "• 图片中包含人物。\n"
            
            if any(word in description_lower for word in ['eat', 'eating', 'food', 'meal']):
                result += "• 人物似乎正在吃东西或与食物相关。\n"
            elif any(word in description_lower for word in ['sleep', 'sleeping', 'bed']):
                result += "• 人物似乎正在睡觉。\n"
            elif any(word in description_lower for word in ['work', 'working', 'computer', 'desk']):
                result += "• 人物似乎正在工作或学习。\n"
            elif any(word in description_lower for word in ['play', 'playing', 'game']):
                result += "• 人物似乎正在玩耍或游戏。\n"
            elif any(word in description_lower for word in ['walk', 'walking', 'run', 'running']):
                result += "• 人物似乎正在走路或跑步。\n"
            else:
                result += "• 人物出现在图片中。\n"
        elif any(word in description_lower for word in ['dog', 'puppy', 'cat', 'kitten', 'animal']):
            result += "• 图片中包含动物。\n"
            if 'dog' in description_lower or 'puppy' in description_lower:
                result += "• 具体是一只狗。\n"
            elif 'cat' in description_lower or 'kitten' in description_lower:
                result += "• 具体是一只猫。\n"
        elif any(word in description_lower for word in ['landscape', 'mountain', 'forest', 'sea', 'ocean', 'beach', 'sky', 'cloud', 'nature', 'tree', 'river', 'sunset', 'sunrise']):
            result += "• 这是一张风景图片。\n"
            if 'mountain' in description_lower:
                result += "• 包含山脉景观。\n"
            elif 'sea' in description_lower or 'ocean' in description_lower or 'beach' in description_lower:
                result += "• 包含海洋或海滩景观。\n"
            elif 'forest' in description_lower or 'tree' in description_lower:
                result += "• 包含森林或树木景观。\n"
        else:
            result += "• 图片中包含其他类型的内容。\n"
        
        self.result_text.insert(tk.END, result)
        self.result_text.config(state=tk.DISABLED)
        
        self.analyze_btn.config(state=tk.NORMAL)
        self.status_label.config(text="分析完成！")
    
    def show_error(self, error_msg):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"分析失败: {error_msg}")
        self.result_text.config(state=tk.DISABLED)
        
        self.analyze_btn.config(state=tk.NORMAL)
        self.status_label.config(text="分析失败")

def main():
    root = tk.Tk()
    app = ImageAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()
