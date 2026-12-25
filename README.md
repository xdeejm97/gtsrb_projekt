# Klasyfikacja znaków drogowych (GTSRB)

Google Colab: włącz GPU (Środowisko wykonawcze -> Zmień typ), wgraj i rozpakuj projekt, potem:

    %cd gtsrb_projekt
    !python train.py cnn
    !python evaluate.py cnn
    !python train.py resnet18
    !python evaluate.py resnet18

Lokalnie najpierw: pip install -r requirements.txt
