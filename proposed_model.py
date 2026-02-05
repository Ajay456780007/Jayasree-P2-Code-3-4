import numpy as np
import pandas as pd
from keras.src.layers import Cropping1D
from keras.utils import plot_model
from keras.layers import Input, Dense, MaxPooling1D, Conv1D, Flatten, Bidirectional, LSTM, Add
import lightgbm as lgb
import os
from keras.models import Model
from Sub_Functions.Evaluate import main_est_parameters
from keras.optimizers import Adam

import numpy as np
import pandas
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Input, Bidirectional, BatchNormalization, Add, Dropout, \
    LayerNormalization, LeakyReLU
import tensorflow as tf

from keras.layers import Conv1D, Conv1DTranspose, MaxPooling1D, BatchNormalization, Multiply, Add, Activation, \
    AveragePooling1D
import keras.backend as K
from keras.models import Model
from keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


class Feature_Pyramid_Attention_1D:

    def __init__(self, layer):
        self.layer = layer
        self.layer_shape = K.int_shape(layer)

    def downsample(self):
        max_pool_1 = MaxPooling1D(pool_size=2, padding="same")(self.layer)

        conv7_1 = Conv1D(self.layer_shape[-1], 7, padding='same', kernel_initializer='he_normal')(max_pool_1)
        conv7_1 = BatchNormalization()(conv7_1)
        conv7_1 = Activation('relu')(conv7_1)

        conv7_2 = Conv1D(self.layer_shape[-1], 7, padding='same', kernel_initializer='he_normal')(conv7_1)
        conv7_2 = BatchNormalization()(conv7_2)
        conv7_2 = Activation('relu')(conv7_2)

        max_pool_2 = MaxPooling1D(pool_size=2, padding="same")(conv7_1)

        conv5_1 = Conv1D(self.layer_shape[-1], 5, padding='same', kernel_initializer='he_normal')(max_pool_2)
        conv5_1 = BatchNormalization()(conv5_1)
        conv5_1 = Activation('relu')(conv5_1)

        conv5_2 = Conv1D(self.layer_shape[-1], 5, padding='same', kernel_initializer='he_normal')(conv5_1)
        conv5_2 = BatchNormalization()(conv5_2)
        conv5_2 = Activation('relu')(conv5_2)

        max_pool_3 = MaxPooling1D(pool_size=2, padding="same")(conv5_1)

        conv3_1 = Conv1D(self.layer_shape[-1], 3, padding='same', kernel_initializer='he_normal')(max_pool_3)
        conv3_1 = BatchNormalization()(conv3_1)
        conv3_1 = Activation('relu')(conv3_1)

        conv3_2 = Conv1D(self.layer_shape[-1], 3, padding='same', kernel_initializer='he_normal')(conv3_1)
        conv3_2 = BatchNormalization()(conv3_2)
        conv3_2 = Activation('relu')(conv3_2)

        upsampled_8 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(conv3_2)

        upsampled_8 = Cropping1D(cropping=(0, 1))(upsampled_8)
        added_1 = Add()([upsampled_8, conv5_2])

        upsampled_16 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(added_1)

        added_2 = Add()([upsampled_16, conv7_2])

        upsampled_32 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(added_2)

        return upsampled_32

    def direct_branch(self):
        conv1 = Conv1D(self.layer_shape[-1], 1, padding='valid', kernel_initializer='he_normal')(self.layer)
        return conv1

    def global_pooling_branch(self):
        global_pool = AveragePooling1D(pool_size=self.layer_shape[1])(self.layer)

        conv1_2 = Conv1D(self.layer_shape[-1], 1, padding='valid', kernel_initializer='he_normal')(global_pool)

        upsampled = Conv1DTranspose(self.layer_shape[-1], self.layer_shape[1], kernel_initializer='he_normal')(conv1_2)

        return upsampled

    def FPA(self):
        down_up_conved = self.downsample()
        direct_conved = self.direct_branch()
        gpb = self.global_pooling_branch()

        multiplied = Multiply()([down_up_conved, direct_conved])
        m = tf.reduce_mean(multiplied, axis=1, keepdims=True)
        added_fpa = Add()([m, gpb])
        return added_fpa


from tensorflow.keras import layers


class MutualCrossAttention(layers.Layer):
    def __init__(self, dropout_rate=0.1, **kwargs):
        super(MutualCrossAttention, self).__init__(**kwargs)
        self.dropout = layers.Dropout(dropout_rate)

    def call(self, x1, x2, training=None):
        """
        x1: (batch, L1, d)
        x2: (batch, L2, d)
        returns: (batch, L1, d)  # same as your PyTorch example
        """
        # query = x1, key = x2
        query = x1
        key = x2
        d = tf.cast(tf.shape(query)[-1], tf.float32)

        # A: x1 attends to x2
        # scores: (batch, L1, L2)
        scores_qk = tf.matmul(query, key, transpose_b=True) / tf.math.sqrt(d)
        attn_weights_qk = tf.nn.softmax(scores_qk, axis=-1)
        attn_weights_qk = self.dropout(attn_weights_qk, training=training)
        # output_A: (batch, L1, d)
        output_A = tf.matmul(attn_weights_qk, x2)

        # B: x2 attends to x1
        # out = x1
        scores_kq = tf.matmul(key, query, transpose_b=True) / tf.math.sqrt(d)
        attn_weights_kq = tf.nn.softmax(scores_kq, axis=-1)
        attn_weights_kq = self.dropout(attn_weights_kq, training=training)
        # output_B: (batch, L2, d), then reproject to L1 if needed
        # here we mirror your PyTorch: use x1 as values to keep shape (batch, L2, d),
        # then transpose back to match L1 if L1 == L2
        output_B = tf.matmul(attn_weights_kq, x1)

        # assume L1 == L2; else you may need additional projections
        output = output_A + output_B  # (batch, L1, d)

        return output

def Proposed_model(x_train, x_test, y_train, y_test, epochs):
    nun_classes = len(np.unique(y_train))+1
    # x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2] * x_train.shape[3])
    # x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2] * x_test.shape[3])
    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)
    inputs = Input(shape=x_train.shape[1:])

    BiLSTM1 = Bidirectional(LSTM(128, return_sequences=True))(inputs)

    BiLSTM2 = Bidirectional(LSTM(units=128, return_sequences=True))(inputs)

    BiLSTM3 = Bidirectional(LSTM(units=64, return_sequences=True))(inputs)

    BiLSTM11 = Bidirectional(LSTM(64, return_sequences=True))(BiLSTM1)

    BiLSTM22 = Bidirectional(LSTM(units=64, return_sequences=True, name="bilstm22"))(BiLSTM2)

    # Added1 = Add()([BiLSTM11, BiLSTM22])

    fpa_out1 = Feature_Pyramid_Attention_1D(BiLSTM11).FPA()

    fpa_out2 = Feature_Pyramid_Attention_1D(BiLSTM22).FPA()

    MCA = MutualCrossAttention()

    mca_out1 = MCA(fpa_out1, fpa_out2)

    # Added2 = Add()([BiLSTM22, BiLSTM3])

    fpa_out1 = Feature_Pyramid_Attention_1D(BiLSTM22).FPA()

    fpa_out2 = Feature_Pyramid_Attention_1D(BiLSTM3).FPA()

    MCA = MutualCrossAttention()

    mca_out2 = MCA(fpa_out1, fpa_out2)

    BiLSTM111 = Bidirectional(LSTM(units=32, return_sequences=True))(mca_out1)

    BiLSTM222 = Bidirectional(LSTM(units=32, return_sequences=True, name="bilstm222"))(mca_out2)

    Added3 = Add()([BiLSTM111, BiLSTM222])

    Flat = Flatten()(Added3)

    Den1 = Dense(units=1024, activation="relu")(Flat)

    Den2 = Dense(units=256, activation="relu")(Den1)

    DEN1 = Dense(units=64, activation="relu")(Den2)

    DEN2 = Dense(units=32, activation="relu")(DEN1)

    DEN3 = Dense(units=16, activation="relu", name="Final_out")(DEN2)

    Final_Dense = Dense(units=nun_classes, activation="softmax")(DEN3)

    Final_model = Model(inputs=inputs, outputs=Final_Dense)

    Final_model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy",
                        metrics=["accuracy"])

    Final_model.fit(x_train, y_train, batch_size=32, epochs=epochs)
    os.makedirs("Saved_models/", exist_ok=True)
    # Final_model.save("Saved_models/DB2.h5")

    Feature_model = Model(inputs=inputs, outputs=Final_model.get_layer("Final_out").output)

    os.makedirs("Architecture/", exist_ok=True)

    plot_model(Feature_model, to_file="Architecture/model1.jpg", show_layer_names=True, show_shapes=True,
               show_layer_activations=True, dpi=900)

    training_feature = Feature_model.predict(x_train)

    testing_Features = Feature_model.predict(x_test)

    lgbm_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=nun_classes,
        n_estimators=1000,
        max_depth=10,
        num_leaves=64,
        learning_rate=0.05,
        verbose=-1
    )

    lgbm_model.fit(training_feature, y_train)

    y_pred = lgbm_model.predict(testing_Features)

    metrics = main_est_parameters(y_test, y_pred)

    return metrics
