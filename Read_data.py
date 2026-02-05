import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from Feature_Extraction.ROI_Extraction import ROI_Extraction
from Feature_Extraction.transformer_features import transformer_based_feature
from Feature_Extraction.GLCM import glcm_statistical_features
from Feature_Extraction.Hybrid_Strctural_pattern import Hybrid_Structural_Pattern
from Feature_Extraction.Hybrid_band_pattern import hybrid_band_pattern

def Preprocessing_csv(data):
    df = data.fillna(data.mean())
    std = StandardScaler().set_output(transform="pandas")

    scaled = std.fit_transform(df)

    return scaled


def Read_data(DB):
    csv_data_path = "Dataset/plant_disease_dataset.csv"
    data1_path = "Dataset/PlantVillage"
    data2_path = "Dataset/PlantVillage-Dataset/raw/color"

    data1_folders = os.listdir(data1_path)
    data2_folders = os.listdir(data2_path)

    data1_splitted_plants = [a.split("_") for a in data1_folders]

    data1_plant_names = [i[0] for i in data1_splitted_plants]

    data1_disease_names = []

    for d in data1_splitted_plants:
        plant = d[0]
        clean = [x for x in d if x != ""]
        if plant == "Pepper":
            check = clean[2:]
            if plant in check:
                disease = " ".join(clean[2:])
            else:
                check.insert(0, "Pepper ")
                disease = " ".join(check)

        else:
            check = clean[1:]
            if plant in check:
                disease = " ".join(clean[1:])
            else:
                check.insert(0, plant)
                disease = " ".join(check)

        data1_disease_names.append(disease)

        data2_splitted_plants = [a.split("_") for a in data2_folders]

        data2_plant_names = [i[0] for i in data2_splitted_plants]

        data2_disease_names = []

        for dd in data2_splitted_plants:
            clean = [x for x in dd if x != ""]
            brackets_removed = [i for i in clean if not (i.startswith("(") or ")" in i)]

            disease = " ".join(brackets_removed)

            data2_disease_names.append(disease)

        image_path1 = [os.path.join(data1_path, j) for j in data1_folders]
        Final_feat=[]
        Final_label=[]
        for index, im in enumerate(image_path1):
            keyword = 0
            images = os.listdir(im)
            for img in images:
                disease = data1_disease_names[index]
                new_path = os.path.join(image_path1[index], img)
                image_loaded = cv2.imread(new_path)
                for i in disease.split():
                    if i == "healthy":
                        keyword = 0
                    else:
                        keyword = 1
                text_data = pd.read_csv(csv_data_path)

                text_label = text_data["disease_present"].values
                text_data = text_data.drop(columns=["disease_present"])
                text_data = Preprocessing_csv(text_data)
                temperature = text_data["temperature"].values
                humidity = text_data["humidity"].values
                rainfall = text_data["rainfall"].values
                soil_PH = text_data["soil_pH"].values

                if keyword == 0:
                    match = np.where(text_label == 0)[0]
                else:
                    match = np.where(text_label == 1)[0]

                select = np.random.choice(match)

                matched_temperature = temperature[select]
                matched_humidity = humidity[select]
                matched_rainfall = rainfall[select]
                matched_soil_PH = soil_PH[select]

                matched_df = pd.DataFrame({
                    "temperature": [matched_temperature],
                    "humidity": [matched_humidity],
                    "rainfall": [matched_rainfall],
                    "soil_pH": [matched_soil_PH]
                })
                ROI_EXT = ROI_Extraction(image_loaded)
                GLCM_Feat = glcm_statistical_features(ROI_EXT)
                # GLCM_Feat = np.expand_dims(np.array([GLCM_Feat]),axis=0)
                trans_feat = transformer_based_feature(ROI_EXT)
                # trans_feat = np.expand_dims(np.array([trans_feat]),axis=0)
                HSP = Hybrid_Structural_Pattern(ROI_EXT)
                # HSP = np.expand_dims(np.array([HSP]),axis=0)
                HBP = hybrid_band_pattern(ROI_EXT)
                # HBP = np.expand_dims(np.array([HBP]),axis=0)
                concated = np.concatenate([GLCM_Feat, trans_feat, HSP, HBP,np.array(matched_df)], axis=1)
                Final_feat.append(concated)
                Final_label.append(keyword)
        os.makedirs(f"data_loader/{DB}/",exist_ok=True)
        np.save(f"data_loader/{DB}/Features.npy",np.array(Final_label))
        np.save(f"data_loader/{DB}/Labels.npy",np.array(Final_label))

