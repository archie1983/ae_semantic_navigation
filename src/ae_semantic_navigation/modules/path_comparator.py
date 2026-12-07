import numpy as np
from PIL import Image
import os, cv2
from ae_path_compare import PathCompare
import pickle
from importlib.resources import files
from .vector_db import VectorDB

class PathComparator:
	def __init__(self, use_dino = True):
		self.pc = PathCompare(use_dino)
		self.use_dino = use_dino
		self.PATH_REF_FILE = "path_refs.pkl"

		self.ref_path_store = files('ae_semantic_navigation.models').joinpath(self.PATH_REF_FILE)

		if os.path.exists(self.ref_path_store):
			with open(self.ref_path_store, "rb") as path_ref_store:
				self.path_refs = pickle.load(path_ref_store)
		else:
			self.path_refs = {}

		self.vdb = VectorDB()

	def reset_db(self):
		self.vdb.reset_database()

	def store_directed_door(self, data):
		# Process the images - both the door only (with suffix d) and whole images (with suffix w)
		received_array_w = np.frombuffer(data['bytes_w'], dtype=data['dtype_w'])
		received_images_w = received_array_w.reshape(data['shape_w'])
		pil_images_w = [Image.fromarray(img) for img in received_images_w]

		received_array_d = np.frombuffer(data['bytes_d'], dtype=data['dtype_d'])
		received_images_d = received_array_d.reshape(data['shape_d'])
		pil_images_d = [Image.fromarray(img) for img in received_images_d]

		#door_imgs_embedding_mean = self.pc.get_mean_path_embedding(pil_images)
		door_img_embedding_w = self.pc.get_embeddings_normalized(pil_images_w)
		door_img_embedding_d = self.pc.get_embeddings_normalized(pil_images_d)

		room_from = data['room_from']

		record_id = self.vdb.store_directed_door(door_img_embedding_w[0], door_img_embedding_d[0], room_from)
		# Send the response back
		response = {
			'success': True,
			'id': record_id
		}

		return response

	def qry_directed_door(self, data):
		# Process the images
		received_array_w = np.frombuffer(data['bytes_w'], dtype=data['dtype_w'])
		received_images_w = received_array_w.reshape(data['shape_w'])
		pil_images_w = [Image.fromarray(img) for img in received_images_w]

		received_array_d = np.frombuffer(data['bytes_d'], dtype=data['dtype_d'])
		received_images_d = received_array_d.reshape(data['shape_d'])
		pil_images_d = [Image.fromarray(img) for img in received_images_d]

		door_img_embedding_w = self.pc.get_embeddings_normalized(pil_images_w)
		door_img_embedding_d = self.pc.get_embeddings_normalized(pil_images_d)

		qry_results = self.vdb.qry_directed_door(door_img_embedding_w[0], door_img_embedding_d[0], complete_only = data['complete_only'])

		# Send the response back
		response = {
			'success': True,
			'qry_results': qry_results
		}
		return response

	def complete_directed_door(self, data):
		room_to = data['room_to']
		self.vdb.complete_directed_door(room_to)
		response = {
			'success': True
		}
		return response

	def clear_all_directed_doors(self):
		self.vdb.clear_all_directed_doors()
		# Send the response back
		response = {
			'success': True
		}
		return response

	def clear_incomplete_directed_doors(self):
		self.vdb.clear_incomplete_directed_doors()
		# Send the response back
		response = {
			'success': True
		}
		return response

	def store_door_transition(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_images = [Image.fromarray(img) for img in received_images]
		room_from = data['room_from']
		room_to = data['room_to']
		early_or_late = data['early_or_late']

		#door_imgs_embedding_mean = self.pc.get_mean_path_embedding(pil_images)
		door_imgs_embedding_mean = self.pc.get_mean_path_embedding_with_odds_filtered(pil_images)

		self.vdb.store_door_transition(door_imgs_embedding_mean, room_from, room_to, early_or_late)

	def qry_door_transition(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_images = [Image.fromarray(img) for img in received_images]

		mean_path_embedding = self.pc.get_mean_path_embedding(pil_images)

		qry_results = self.vdb.qry_door_transition(mean_path_embedding)

		# Send the response back
		response = {
			'success': True,
			'qry_results': qry_results
		}

		return response

	def store_door_pics_of_transition(self, data):
		# process all received images
		received_items = data['door_pics']
		door_pics = []

		#print("AE: store_door_pics_of_transition:: data == ", data)

		for item in received_items:
			# Reconstruct the raw binary buffer back to an active NumPy array
			np_arr = np.frombuffer(item['bytes'], dtype=item['dtype'])
			#img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
			received_img = np_arr.reshape(item['shape'])
			pil_image = Image.fromarray(received_img)
			door_pics.append(pil_image)

		# Pass the individual image crops directly to DINOv3
		#door_imgs_embeddings = self.pc.get_simple_batch_encoded_images(door_pics)
		door_imgs_embeddings = self.pc.get_potentially_ambiguous_batch_embeddings(door_pics)
		#door_imgs_embedding_mean = self.pc.get_mean_path_embedding_with_odds_filtered(door_pics)

		room_from = data['room_from']
		room_to = data['room_to']
		door_bboxes = data['door_bboxes']
		source_snp = data['source_snp']

		self.vdb.store_doors_imgs(door_imgs_embeddings, room_from, room_to, door_bboxes, source_snp)

	def store_anchor_point(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_images = [Image.fromarray(img) for img in received_images]

		current_room = data['current_room']

		# door_imgs_embedding_mean = self.pc.get_mean_path_embedding(pil_images)
		anchor_embedding_mean = self.pc.get_mean_path_embedding_with_odds_filtered(pil_images)

		self.vdb.store_anchor_point(anchor_embedding_mean, current_room)

	def qry_anchor_point(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_images = [Image.fromarray(img) for img in received_images]

		mean_path_embedding = self.pc.get_mean_path_embedding(pil_images)
		#anchor_embedding_mean = self.pc.get_mean_path_embedding_with_odds_filtered(pil_images) # Do we want to filter odds out here?

		qry_results = self.vdb.qry_anchor_point(mean_path_embedding)

		# Send the response back
		response = {
			'success': True,
			'qry_results': qry_results
		}

		return response

	def qry_door_pics_of_transition(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_image = Image.fromarray(received_images[0])
		source_snp = data['source_snp']

		door_pic_embedding = self.pc.get_single_img_embedding(pil_image)

		qry_results = self.vdb.qry_door_img(door_pic_embedding, source_snp)

		# Send the response back
		response = {
			'success': True,
			'qry_results': qry_results
		}

		return response

	def store_ref_path(self, data):
		# Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		pil_images = [Image.fromarray(img) for img in received_images]
		path_id = data['path_id']

		mean_path_embedding = self.pc.get_mean_path_embedding(pil_images)

		# if we already have this path_id (e.g., 'LVINGROOM_TO_KITCHEN') in the collection, then
		# append to the set of this type of paths. If not, create the set.
		if path_id in self.path_refs:
			self.path_refs[path_id].add(mean_path_embedding)
		else:
			self.path_refs[path_id] = set()
			self.path_refs[path_id].add(mean_path_embedding)

		# now store this collection
		with open(self.ref_path_store, "wb") as path_ref_store:
			pickle.dump(self.path_refs, path_ref_store)

		# Send the response back
		response = {
			'success': True
		}
		## debug
		path_id = str(path_id)
		os.makedirs(path_id, exist_ok=True)
		cnt = 0
		for img in received_images:
			cnt += 1
			cv2.imwrite(os.path.join(path_id, str(cnt) + ".png"), img)
		## /debug

		return response

	def qry_path_similarity(self, data):
		# 2. Process the images
		received_array = np.frombuffer(data['bytes'], dtype=data['dtype'])
		received_images = received_array.reshape(data['shape'])
		# get x images from the received (x, 64, 64, 3) tensor. This will be our path to compare
		pil_images = [Image.fromarray(img) for img in received_images]
		# compare that path against all reference paths
		mean_path_embedding = self.pc.get_mean_path_embedding(pil_images)
		if self.use_dino:
			cmp_res = {k: float(max(self.pc.compare_mean_path_embeddings(v, mean_path_embedding))) for k, v in self.path_refs.items()}
		else:
			cmp_res = {k: self.pc.compare_mean_path_embeddings(v, mean_path_embedding)[1] for k, v in self.path_refs.items()}

		# print(cmp_res)
		# find the best match and return both the score and the reference match buffer
		best_match = max(cmp_res.items(), key=lambda k: k[1])
		response = {
			'best_match_ref': best_match[0],
			'best_match_score': best_match[1],
			'success': True
		}
		## debug
		path_id = "tmp_cmp"
		os.makedirs(path_id, exist_ok=True)
		cnt = 0
		for img in received_images:
			cnt += 1
			cv2.imwrite(os.path.join(path_id, str(cnt) + ".png"), img)
		## /debug
		# for k, v in self.path_refs.items():
		#	cmp_res = self.pc.compare_paths(v, pil_images)

		return response
