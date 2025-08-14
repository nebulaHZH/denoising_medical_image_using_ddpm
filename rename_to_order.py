import os

if __name__ == "__main__":
    dataset_path = "D:/0-nebula/dataset/archive/Noisy_folder"
    output_path = "D:/0-nebula/dataset/archive/Noisy_folder_order"
    if not os.path.exists(dataset_path):
        assert False, "Dataset path does not exist"
    if not os.path.exists(output_path):
        os.mkdir(output_path)
    # 获取并排序文件列表
    paths = sorted(os.listdir(dataset_path))
    # 把文件名更改为序号后保存到outpath文件夹下
    for i, path in enumerate(paths):
        os.rename(os.path.join(dataset_path, path), os.path.join(output_path, str(i+1) + ".jpg"))
        print(f"{i} / {len(paths)}")