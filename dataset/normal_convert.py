import os
text_dir = 'labels/val'
os.makedirs(text_dir,exist_ok=True)
count = 0
for img in os.listdir('images/val'):    
    if img.startswith('6') and img.lower().endswith(('.jpg','.png','.jpeg','.bmp')):
        name = img.rsplit('.', 1)[0]
        txt_path = os.path.join(text_dir,f'{name}.txt')
        if not os.path.exists(txt_path):
            open(txt_path,'w').close()
            count += 1
print(f'成功为{count}张normal图片生成空标签文件')