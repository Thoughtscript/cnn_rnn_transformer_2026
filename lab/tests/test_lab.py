import unittest

import numpy as np
import torch

from common.generate_data import forecast_data, image_data, sequence_data
from common.models import (ImageCNN, LSTMForecast, LSTMOrder, VanillaRNNForecast,
                           VanillaRNNOrder)
from train_all import TEST_START, TRAIN_END, WINDOW, windows


class LabTests(unittest.TestCase):
    def test_vanilla_rnn_and_lstm_are_distinct_recurrent_architectures(self):
        forecast_rnn, forecast_lstm = VanillaRNNForecast(), LSTMForecast()
        order_rnn, order_lstm = VanillaRNNOrder(), LSTMOrder()
        self.assertIsInstance(forecast_rnn.rnn, torch.nn.RNN)
        self.assertIsInstance(order_rnn.rnn, torch.nn.RNN)
        self.assertIsInstance(forecast_lstm.rnn, torch.nn.LSTM)
        self.assertIsInstance(order_lstm.rnn, torch.nn.LSTM)
        self.assertEqual(forecast_rnn(torch.zeros(2, 24, 1)).shape, (2,))
        self.assertEqual(forecast_lstm(torch.zeros(2, 24, 1)).shape, (2,))
        self.assertEqual(order_rnn(torch.zeros(2, 16, 1)).shape, (2, 2))
        self.assertEqual(order_lstm(torch.zeros(2, 16, 1)).shape, (2, 2))

    def test_forecast_splits_use_only_past_values(self):
        data = forecast_data()
        series = data[:, 1]
        for start, end in ((WINDOW, TRAIN_END), (TRAIN_END, TEST_START),
                           (TEST_START, len(series))):
            x, y = windows(series, start, end)
            np.testing.assert_array_equal(x[0], series[start - WINDOW:start])
            self.assertEqual(y[0], series[start])
            self.assertEqual(len(y), end - start)
        with self.assertRaises(ValueError):
            windows(series, WINDOW - 1, TRAIN_END)

    def test_shift_is_confined_to_test_period(self):
        data = forecast_data()
        np.testing.assert_array_equal(data[:TEST_START, 1], data[:TEST_START, 2])
        np.testing.assert_allclose(data[TEST_START:, 2] - data[TEST_START:, 1], 2.5)

    def test_position_cnn_cannot_distinguish_translations(self):
        rows = [r for r in image_data() if r[0] == "position" and r[1] == "test"]
        images = np.asarray([r[3:] for r in rows], dtype=np.float32).reshape(-1, 1, 16, 16)
        torch.manual_seed(42)
        model = ImageCNN().eval()
        with torch.no_grad():
            outputs = model(torch.from_numpy(images)).numpy()
            np.testing.assert_allclose(outputs, np.broadcast_to(outputs[0], outputs.shape),
                                       atol=1e-6)

    def test_sequence_order_and_long_split(self):
        for split, label, length, *values in sequence_data():
            self.assertEqual(len(values), 32)
            self.assertEqual(length, 32 if split == "long_test" else 16)
            self.assertTrue(all(value == "" for value in values[length:]))
            signs = [value for value in values[:length] if abs(value) == 1]
            self.assertEqual(signs, [1, -1] if label else [-1, 1])


if __name__ == "__main__":
    unittest.main()
