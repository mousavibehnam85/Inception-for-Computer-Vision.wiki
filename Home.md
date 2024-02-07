Welcome to the Inception-for-Computer-Vision wiki!

# The Code presents a list of the objects in a given photo

     import tensorflow as tf
     from tensorflow.keras.applications.inception_v3 import InceptionV3,preprocess_input, decode_predictions# 
     from tensorflow.keras.preprocessing import image
     import numpy as np
     import os


     model = InceptionV3(weights='imagenet')

     # Function to preprocess the image
     def preprocess_image(img_path):
          # Load the image file, resizing it to 299x299 pixels
          img = image.load_img(img_path, target_size=(299, 299))
          # Convert the image to a numpy array
          img_array = image.img_to_array(img)
          # Expand the shape of the array to (1, 299, 299, 3) for batch processing
          # (assuming you are passing a single image)
          img_array_expanded_dims = np.expand_dims(img_array, axis=0)
          # Use the preprocess_input function specific to Inception v3
          return preprocess_input(img_array_expanded_dims)

       # Function to classify the image and print top 3 predictions
       def classify_image(model, img_path):
           # Preprocess the image
           processed_image = preprocess_image(img_path)
           # Make predictions
           predictions = model.predict(processed_image)
           # Decode and print the top 3 predictions
           top_predictions = decode_predictions(predictions, top=10)[0]
           for i, (imagenet_id, label, score) in enumerate(top_predictions):
               print(f"{i + 1}: {label} ({score:.2f})")


      # Example usage
      img_path = "/Users/behnam/python-projects/Neural Network/Computer Vision/CV_for_Pretrainedv3/Tabby.png"
      predictions = classify_image(model, img_path)
      print(predictions)
<img width="1016" alt="Screen Shot 2024-02-07 at 10 54 40 AM" src="https://github.com/mousavibehnam85/Inception-for-Computer-Vision/assets/154640858/26131696-64d3-4377-b1bc-e8dfdc670418">

