import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO

def test_image_analysis():
    print("正在测试图片分析核心功能...")
    print("=" * 50)
    
    print("\n1. 加载AI模型...")
    try:
        model_name = "Salesforce/blip-image-captioning-base"
        print(f"   正在从Hugging Face加载模型: {model_name}")
        processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(model_name)
        print("   ✓ 模型加载成功！")
    except Exception as e:
        print(f"   ✗ 模型加载失败: {e}")
        return False
    
    print("\n2. 测试图片分析功能...")
    try:
        test_urls = [
            "https://images.unsplash.com/photo-1544005313-94ddf0286df2?w=400&h=300&fit=crop",
            "https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=400&h=300&fit=crop",
            "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400&h=300&fit=crop"
        ]
        
        test_descriptions = [
            "人物图片测试（一个人在户外）",
            "动物图片测试（一只狗）",
            "风景图片测试（山脉风景）"
        ]
        
        for i, (url, desc) in enumerate(zip(test_urls, test_descriptions), 1):
            print(f"\n   {desc}...")
            
            try:
                response = requests.get(url, timeout=10)
                image = Image.open(BytesIO(response.content)).convert('RGB')
                
                inputs = processor(image, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_length=100,
                        num_beams=5,
                        early_stopping=True,
                        do_sample=True,
                        temperature=0.7
                    )
                
                description = processor.decode(outputs[0], skip_special_tokens=True)
                print(f"      图片描述: {description.capitalize()}")
                
                description_lower = description.lower()
                
                if any(word in description_lower for word in ['person', 'people', 'man', 'woman', 'child', 'girl', 'boy']):
                    print(f"      分析结果: 图片中包含人物")
                elif any(word in description_lower for word in ['dog', 'puppy', 'cat', 'kitten', 'animal']):
                    print(f"      分析结果: 图片中包含动物")
                elif any(word in description_lower for word in ['landscape', 'mountain', 'forest', 'sea', 'ocean', 'beach', 'sky', 'cloud', 'nature', 'tree', 'river', 'sunset', 'sunrise']):
                    print(f"      分析结果: 这是一张风景图片")
                else:
                    print(f"      分析结果: 图片中包含其他类型的内容")
                    
                print(f"      ✓ 测试{i}成功！")
                
            except Exception as e:
                print(f"      ✗ 测试{i}失败: {e}")
                continue
        
    except Exception as e:
        print(f"   ✗ 图片分析测试失败: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("所有核心功能测试完成！")
    print("=" * 50)
    
    print("\n程序使用说明:")
    print("1. 运行 python image_analyzer.py 启动GUI界面")
    print("2. 点击'上传图片'按钮选择要分析的图片")
    print("3. 点击'分析图片'按钮开始分析")
    print("4. 查看右侧的分析结果")
    
    return True

if __name__ == "__main__":
    test_image_analysis()
