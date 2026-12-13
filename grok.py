'''
  ******************************************************************************************
      Assembly:                dongr
      Filename:                grok.py
      Author:                  Terry D. Eppler
      Created:                 05-31-2022

      Last Modified By:        Terry D. Eppler
      Last Modified On:        12-27-2025
  ******************************************************************************************
  <copyright file="grok.py" company="Terry D. Eppler">

	     grok.py
	     Copyright ©  2024  Terry Eppler

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”),
     to deal in the Software without restriction,
     including without limitation the rights to use,
     copy, modify, merge, publish, distribute, sublicense,
     and/or sell copies of the Software,
     and to permit persons to whom the Software is furnished to do so,
     subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
     INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
     FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
     IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
     DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
     ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
     DEALINGS IN THE SOFTWARE.

     You can contact me at:  terryeppler@gmail.com or eppler.terry@epa.gov

  </copyright>
  <summary>
    Grok xAI API  for dongr.
  </summary>
  ******************************************************************************************
'''
import base64
import json
import io
import zipfile
import xml.etree.ElementTree as ET
import pymupdf
import requests
from pathlib import Path
from typing import Any, List, Optional, Dict, Union
import config as cfg
from boogr import Error, Logger
from pydantic import BaseModel
from xai_sdk.proto import chat_pb2
from xai_sdk import Client
from xai_sdk.tools import web_search, x_search, collections_search, code_execution
from xai_sdk.chat import user, system, image, file, assistant

def encode_image( image_path: str ) -> str:
	"""Encode image.
	
	Purpose:
	    Reads a local image file and returns its base64-encoded text.
	
	Args:
	    image_path (str): Required local image file path.
	
	Returns:
	    str: Base64-encoded image content.
	
	Raises:
	    Error: Logged file-access or argument error.
	"""
	try:
		throw_if( 'path', image_path )
		with open( image_path, 'rb' ) as image_file:
			return base64.b64encode( image_file.read( ) ).decode( 'utf-8' )
	except Exception as e:
		exception = Error( e )
		exception.module = 'grok'
		exception.cause = 'encode_image'
		exception.method = 'encode_image( image_path: str ) -> str'
		Logger( ).write( exception )
		raise exception

def throw_if( name: str, value: object ) -> None:
	"""Validate a public argument or provider result.

	Purpose:
		Check required values, request options and provider results without coercion.

	Args:
		name (str): Argument or request group identifying the applicable contract.
		value (object): Original input, related option tuple or provider result.

	Returns:
		None: Valid values remain unchanged.

	Raises:
		TypeError: An argument has the wrong type.
		ValueError: A required value is empty or an option violates its contract.
	"""
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be None.' )
	
	if isinstance( value, str ) and not value.strip( ):
		raise ValueError( f'Argument "{name}" cannot be empty.' )

	if isinstance( value, ( list, tuple, dict, set, bytes, bytearray ) ) and not value:
		raise ValueError( f'Argument "{name}" cannot be empty.' )

	if name == 'sampling':
		temperature, top_p, max_tokens, frequency, presence, store, previous_id, include = value
		if temperature is not None:
			throw_if( 'temperature', temperature )
		if top_p is not None:
			throw_if( 'top_p', top_p )
		if max_tokens is not None:
			throw_if( 'max_tokens', max_tokens )
		throw_if( 'frequency', frequency )
		throw_if( 'presence', presence )
		throw_if( 'store', store )
		if previous_id not in ( None, '' ):
			throw_if( 'previous_id', previous_id )
		if include is not None and include != [ ]:
			throw_if( 'include', include )
		return

	if name in ( 'limit', 'max_chars', 'max_tools', 'max_tokens' ):
		minimum = 1 if name == 'limit' else 0
		if type( value ) is not int or value < minimum:
			raise ValueError( f'{name} must be an integer of at least {minimum}.' )

	if name in ( 'store', 'stream', 'is_parallel', 'background', 'with_timestamps', 'text_normalization' ):
		if type( value ) is not bool:
			raise TypeError( f'{name} must be a Boolean.' )
		if name == 'background' and value:
			raise ValueError( 'The native chat client does not support background execution.' )

	if name in ( 'temperature', 'top_p', 'frequency', 'presence', 'speed' ):
		lower, upper = { 'temperature': ( 0, 2 ), 'top_p': ( 0, 1 ), 'speed': ( 0.25, 4 ) }.get( name, ( -2, 2 ) )
		if type( value ) not in ( int, float ) or not lower <= value <= upper:
			raise ValueError( f'{name} must be between {lower} and {upper}.' )

	if name in ( 'tools', 'context', 'allowed_domains', 'stops', 'include' ):
		if not isinstance( value, list ):
			raise TypeError( f'{name} must be a list.' )
		if name in ( 'allowed_domains', 'stops', 'include' ) and any(
			not isinstance( item, str ) or not item or ( name != 'stops' and not item.strip( ) ) for item in value ):
			raise ValueError( f'{name} must contain nonempty strings.' )

	if name == 'stream_handler' and not callable( value ):
		raise TypeError( 'stream_handler must be callable.' )

	if name == 'pagination_token' and ( not isinstance( value, str ) or value != value.strip( ) ):
		raise ValueError( 'Provide a pagination token without surrounding whitespace.' )

	if name in ( 'file_id', 'collection_id', 'model', 'file_name', 'previous_id', 'store_id', 'team_id' ) and isinstance( value, str ):
		if value != value.strip( ) or any( char in value for char in '\r\n' ):
			raise ValueError( f'Invalid whitespace in {name}.' )

	if name in ( 'tool_choice', 'reasoning', 'order', 'sort_by', 'detail', 'purpose', 'codec', 'sample_rate', 'bit_rate' ):
		selection, options = value
		if selection not in options or type( selection ) is not type( options[ 0 ] ):
			raise ValueError( f'Unsupported {name}: {selection}.' )

	if name == 'audio_destination':
		filepath, audio_path = value
		if not isinstance( filepath, str ) or not isinstance( audio_path, str ):
			raise TypeError( 'Audio destinations must be strings.' )
		if filepath and audio_path and filepath != audio_path:
			raise ValueError( 'Conflicting audio destinations.' )

	if name == 'audio_setting':
		key, supplied, configured = value
		if type( configured ) is not int or ( supplied is not None and ( type( supplied ) is not int or supplied != configured ) ):
			raise ValueError( f'Conflicting or invalid {key}.' )

	if name == 'optimize_streaming_latency' and ( type( value ) is not int or value < 0 ):
		raise ValueError( 'Streaming latency must be a nonnegative integer.' )

	# Required Argument Types
	if name in ( 'model', 'file_name', 'previous_id', 'team_id', 'voice_id', 'language', 'prompt', 'path', 'file_path', 'file_id', 'query',
		'text', 'target_language', 'store_id', 'collection_id', 'method', 'name',
		'mime_type', 'image_url', 'output_text', 'transcript', 'translation', ) and not isinstance( value, str ):
		raise TypeError( f'Argument "{name}" must be a string.' )

	if name in ( 'file_ids', 'store_ids', 'vector_store_ids' ) and (
		not isinstance( value, list ) or any(
			not isinstance( item, str ) or not item or item != item.strip( ) for item in value ) ):
		raise ValueError( f'Argument "{name}" must contain nonempty strings.' )

	if name in ( 'file_data', 'collection', 'payload', 'params', 'fields' ) and not isinstance( value, dict ):
		raise TypeError( f'Argument "{name}" must be a dictionary.' )

	if name in ( 'image_data', 'audio' ) and not isinstance( value, bytes ):
		raise TypeError( f'Argument "{name}" must contain bytes.' )

	if name == 'speech_text' and ( not isinstance( value, str ) or len( value ) > 60000 ):
		raise ValueError( 'text must not exceed 60000 characters.' )

	if name == 'tool_name' and value not in ( 'web_search', 'x_search', 'collections_search', 'code_execution' ):
		raise ValueError( f'Unsupported tool: {value}' )

	if name == 'native_tool' and not isinstance( value, chat_pb2.Tool ):
		raise TypeError( 'Expected an xAI SDK Tool object.' )

	if name == 'response_format' and not (
		isinstance( value, chat_pb2.ResponseFormat ) or
		( isinstance( value, type ) and issubclass( value, BaseModel ) ) or
		( isinstance( value, str ) and value in ( 'text', 'json_object', 'json_schema' ) ) ):
		raise ValueError( 'Unsupported response format.' )

	if name == 'response_schema' and not (
		isinstance( value, dict ) or
		( isinstance( value, type ) and issubclass( value, BaseModel ) ) ):
		raise TypeError( 'Expected a JSON schema dictionary or Pydantic model class.' )

	if name == 'context_message':
		if not isinstance( value, dict ) or value.get( 'role' ) not in ( 'system', 'user', 'assistant' ):
			raise ValueError( 'Unsupported conversation message role.' )
		content = value.get( 'content' )
		if not isinstance( content, str ) or not content.strip( ):
			raise ValueError( 'Conversation messages must contain nonempty text.' )

	if name == 'grounded_filter':
		raise ValueError( 'xai-sdk 1.21.0 does not support metadata filters for collection search.' )

	if name == 'expires_after' and ( type( value ) is not int or ( value != 0 and not 3600 <= value <= 2592000 ) ):
		raise ValueError( 'File expiration must be zero or between 3600 and 2592000 seconds.' )

	if name == 'method' and value not in ( 'GET', 'POST', 'PUT', 'PATCH', 'DELETE' ):
		raise ValueError( 'Unsupported management HTTP method.' )

	if name == 'stt_options':
		model, formatting, language, terms, multichannel = value
		if model != 'grok-voice-transcribe-2.0':
			raise ValueError( 'Unsupported transcription model.' )
		if type( formatting ) is not bool or type( multichannel ) is not bool:
			raise TypeError( 'Transcription flags must be Boolean.' )
		if formatting and not language:
			raise ValueError( 'Text formatting requires a language.' )
		items = [ terms ] if isinstance( terms, str ) and terms else terms
		if not isinstance( language, str ) or ( language and not language.strip( ) ):
			raise ValueError( 'Invalid transcription language.' )
		if not isinstance( terms, ( str, list ) ) or ( items and ( not isinstance( items, list ) or len( items ) > 100 or any( not isinstance( item, str ) or not item.strip( ) or len( item ) > 50 for item in items ) ) ):
			raise ValueError( 'Provide at most 100 nonempty keyterms of at most 50 characters.' )

	if name == 'image_options':
		model, number, aspect, resolution, quality, output = value
		if model not in cfg.GROK_GENERATION:
			raise ValueError( 'Unsupported image model.' )
		if type( number ) is not int or not 1 <= number <= 10:
			raise ValueError( 'Image count must be between 1 and 10.' )
		if aspect not in ( 'auto', '1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '2:1', '1:2', '19.5:9', '9:19.5', '20:9', '9:20' ):
			raise ValueError( 'Unsupported aspect ratio.' )
		if resolution not in ( 'auto', '1k', '2k' ) or quality not in ( 'auto', 'low', 'medium' ):
			raise ValueError( 'Unsupported image resolution or quality.' )
		if quality != 'auto' and model != 'grok-imagine-image-2.0':
			raise ValueError( 'Quality selection requires Grok Imagine Image 2.0.' )
		if output not in ( 'url', 'b64_json' ):
			raise ValueError( 'Unsupported image output format.' )

	if name == 'image_source':
		path, url = value
		if not isinstance( path, str ) or not isinstance( url, str ):
			raise TypeError( 'Image path and URL must be strings.' )
		if bool( path ) == bool( url ):
			raise ValueError( 'Supply exactly one local image path or image URL.' )
		if not ( path or url ).strip( ):
			raise ValueError( 'The image source cannot be blank.' )

class Grok( ):
	"""Shared xAI client configuration and provider state.

	Purpose:
		Initialize the environment-backed API settings and the conversation fields used by
		Donger's specialized providers without opening a connection.

	Attributes:
		api_key (Optional[str]): Credential loaded from config.XAI_API_KEY.
		timeout (Optional[float]): Request deadline in seconds.
		base_url (Optional[str]): Root URL for xAI inference requests.
		model (Optional[str]): Active provider model identifier.
		store_messages (Optional[bool]): Whether to persist the conversation on the server.
		response_format (Any): Output selection or structured schema.
		temperature (Optional[float]): Sampling temperature.
		top_percent (Optional[float]): Nucleus probability mass.
		frequency_penalty (Optional[float]): Penalty for repeated tokens.
		presence_penalty (Optional[float]): Penalty for previously used tokens.
		max_output_tokens (Optional[int]): Response token budget.
		tool_choice (Optional[str]): Tool selection policy.
		tools (Optional[List[Any]]): Selected server tools.
		stops (Optional[List[str]]): Sequences that terminate generation.
		instructions (Optional[str]): System-level instructions.
		content (Optional[str]): Current message text.
		messages (Optional[List[Dict[str, Any]]]): Conversation history.
		collections (Optional[Dict[str, str]]): Collection labels mapped to provider identifiers.
		stores (Optional[Dict[str, str]]): Configured vector store identifiers.
		files (Optional[Dict[str, str]]): Document names mapped to file identifiers.
	"""
	api_key: Optional[ str ]
	timeout: Optional[ float ]
	base_url: Optional[ str ]
	model: Optional[ str ]
	store_messages: Optional[ bool ]
	response_format: Any
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: Optional[ float ]
	presence_penalty: Optional[ float ]
	max_output_tokens: Optional[ int ]
	tool_choice: Optional[ str ]
	tools: Optional[ List[ Any ] ]
	stops: Optional[ List[ str ] ]
	instructions: Optional[ str ]
	content: Optional[ str ] = None
	messages: Optional[ List[ Dict[ str, Any ] ] ]
	collections: Optional[ Dict[ str, str ] ]
	stores: Optional[ Dict[ str, str ] ]
	files: Optional[ Dict[ str, str ] ]
	
	def __init__( self ) -> None:
		"""Initialize shared provider state.

		Purpose:
			Read the configured inference endpoint and credential and initialize empty request state.

		Returns:
			None: The provider is ready for subclass configuration.
		"""
		self.api_key = cfg.XAI_API_KEY
		self.base_url = cfg.XAI_BASE_URL
		self.timeout = None
		self.instructions = None
		self.store_messages = None
		self.model = None
		self.max_output_tokens = None
		self.temperature = None
		self.top_percent = None
		self.tool_choice = None
		self.tools = [ ]
		self.frequency_penalty = None
		self.presence_penalty = None
		self.response_format = None
		self.messages = [ ]
		self.stops = [ ]
		self.stores = None
		self.collections = None
		self.files = None

class Chat( Grok ):
	"""Provide xAI Grok text-generation workflow support.
	
	Purpose:
		Provides synchronous and streaming text generation through the xAI Python SDK. The
		class builds provider-native chat, tool, conversation-history, structured-output, and
		reasoning configuration from arguments assigned to object members before executing an
		xAI request.
	
	Attributes:
		client (Optional[Client]): xAI SDK client.
		chat (Any): Provider chat object used by the current request.
		model (str): Grok model used by the current request.
		prompt (str): User prompt used by the current request.
		temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default.
		top_percent (Optional[float]): Probability mass from 0 to 1, or None for the model default.
		frequency_penalty (float): Frequency penalty from -2 to 2.
		presence_penalty (float): Presence penalty from -2 to 2.
		max_output_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default.
		stops (List[str]): Stop sequences.
		store_messages (bool): Indicates whether xAI stores request messages.
		stream (bool): Indicates whether streaming is enabled.
		response_format (Any): Provider structured-output configuration.
		context (List[Dict[str, Any]]): Prior conversation messages.
		instructions (str): Optional system instruction.
		include (List[str]): Optional provider response inclusions.
		tool_choice (str): Provider tool-selection mode.
		previous_id (str): Previous stored response identifier.
		previous_response_id (str): Previous stored response identifier.
		parallel_tools (bool): Indicates whether parallel tool calls are enabled.
		max_tools (int): Maximum server-side tool turns.
		tools (List[Any]): Application-selected tool names or tool definitions.
		tool_objects (List[Any]): Provider-ready tool objects.
		tool_settings (Dict[str, Any]): Current tool factory arguments.
		reasoning (str): Requested reasoning-effort level.
		allowed_domains (List[str]): Domains permitted for Web Search.
		vector_store_ids (List[str]): Collection identifiers used by Collections Search.
		output_text (str): Text extracted from the latest response.
		response (Any): Latest xAI response.
		usage (Any): Usage metadata from the latest response.
		background (bool): Compatibility flag for foreground execution.
		chat_values (Dict[str, Any]): Keyword arguments for native chat creation.
		chunk_content (str): Latest incremental text from a streaming response.
		collections (Dict[str, str]): Collection labels mapped to provider IDs.
		files (Dict[str, str]): Document names mapped to provider file IDs.
		message_content (str): Current history message text.
		parts (List[str]): Streamed text fragments in arrival order.
		response_content (str): Text received from the native chat response.
		response_schema (Any): Structured output schema or Pydantic model.
		role (str): Conversation role of the current message.
		stream_handler (Any): Optional callback receiving each text delta.
		timeout (float): Request deadline in seconds.
		tool_name (str): Selected server tool identifier.
	"""
	background: bool
	chat_values: Dict[ str, Any ]
	chunk_content: str
	collections: Dict[ str, str ]
	files: Dict[ str, str ]
	message_content: str
	parts: List[ str ]
	response_content: str
	response_schema: Any
	role: str
	stream_handler: Any
	tool_name: str
	client: Optional[ Client ]
	chat: Any
	model: str
	prompt: str
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: float
	presence_penalty: float
	max_output_tokens: Optional[ int ]
	stops: List[ str ]
	store_messages: bool
	stream: bool
	response_format: Any
	context: List[ Dict[ str, Any ] ]
	instructions: str
	include: List[ str ]
	tool_choice: str
	previous_id: str
	previous_response_id: str
	parallel_tools: bool
	max_tools: int
	tools: List[ Any ]
	tool_objects: List[ Any ]
	tool_settings: Dict[ str, Any ]
	reasoning: str
	allowed_domains: List[ str ]
	vector_store_ids: List[ str ]
	output_text: str
	response: Any
	usage: Any
	
	def __init__( self, model: str='grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI Grok text-generation configuration and runtime state without
			executing a provider request.
		
		Args:
			model (str): Default Grok text-generation model. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.model = model
		self.prompt = ''
		self.temperature = None
		self.top_percent = None
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_output_tokens = 0
		self.stops = [ ]
		self.store_messages = False
		self.stream = False
		self.background = False
		self.response_format = None
		self.response_schema = None
		self.context = [ ]
		self.instructions = ''
		self.include = [ ]
		self.tool_choice = ''
		self.previous_id = ''
		self.previous_response_id = ''
		self.parallel_tools = False
		self.max_tools = 0
		self.tools = [ ]
		self.tool_objects = [ ]
		self.tool_settings = { }
		self.reasoning = ''
		self.allowed_domains = [ ]
		self.vector_store_ids = [ ]
		self.output_text = ''
		self.response = None
		self.usage = None
		self.chat_values = { }
		self.parts = [ ]
		self.collections = cfg.GROK_COLLECTIONS.copy( )
		self.files = cfg.GROK_DOCUMENTS.copy( )
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Get model options.
		
		Purpose:
			Returns Grok text-generation models exposed by the wrapper.
		
		Returns:
			List[str]: Available Grok model identifiers.
		"""
		return cfg.GROK_TEXT_MODELS.copy( )
	
	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Returns optional xAI SDK response inclusions exposed by the wrapper.
		
		Returns:
			List[str]: Supported include values.
		"""
		return [ 'verbose_streaming', ]
	
	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns xAI server-side tools implemented by the wrapper.
		
		Returns:
			List[str]: Supported server-side tool names.
		"""
		return [ 'web_search', 'x_search', 'collections_search', 'code_execution', ]
	
	@property
	def choice_options( self ) -> List[ str ]:
		"""Get tool-choice options.
		
		Purpose:
			Returns xAI tool-selection modes exposed by the wrapper.
		
		Returns:
			List[str]: Supported tool-selection values.
		"""
		return [ 'auto', 'required', 'none', ]
	
	@property
	def format_options( self ) -> List[ str ]:
		"""Get response-format options.
		
		Purpose:
			Returns response-format selections supported by the wrapper.
		
		Returns:
			List[str]: Supported response-format values.
		"""
		return [ 'text', 'json_object', 'json_schema', ]
	
	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get reasoning options.
		
		Purpose:
			Returns reasoning-effort values exposed by the wrapper.
		
		Returns:
			List[str]: Supported reasoning-effort values.
		"""
		return [ 'none', 'low', 'medium', 'high', 'xhigh', ]
	
	@property
	def modality_options( self ) -> List[ str ]:
		"""Get modality options.
		
		Purpose:
			Returns the response modality supported by the Grok Chat wrapper.
		
		Returns:
			List[str]: Supported response modalities.
		"""
		return [ 'text', ]
	
	@property
	def media_options( self ) -> List[ str ]:
		"""Get media options.
		
		Purpose:
			Returns the media-detail selection retained by the application interface.
		
		Returns:
			List[str]: Supported media-detail selections.
		"""
		return [ 'auto', ]
	
	def supports_reasoning_model( self, model: str ) -> bool:
		"""Determine reasoning-model support.
		
		Purpose:
			Determines whether a required Grok model accepts an explicit reasoning-effort
			configuration.
		
		Args:
			model (str): Required Grok model identifier.
		
		Returns:
			bool: True when the model supports explicit reasoning effort.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'model', model )
			return model in cfg.GROK_REASONING_EFFORTS
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'supports_reasoning_model( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception
	
	def build_tools( self, tools: Optional[ List[ Any ] ]=None, allowed_domains: Optional[ List[ str ] ]=None, vector_store_ids: Optional[ List[ str ] ]=None ) -> List[ Any ]:
		"""Build provider tools.
		
		Purpose:
			Builds provider-native Web Search, X Search, Collections Search, and code-execution
			tools from application selections.
		
		Args:
			tools (Optional[List[Any]]): Selected tool names or provider tool objects. Defaults to None.
			allowed_domains (Optional[List[str]]): Domains permitted for Web Search. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
		
		Returns:
			List[Any]: Provider-ready xAI tool objects.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if tools is not None and tools != [ ]:
				throw_if( 'tools', tools )
			if allowed_domains is not None and allowed_domains != [ ]:
				throw_if( 'allowed_domains', allowed_domains )
			self.tools = tools if tools is not None else [ ]
			self.allowed_domains = allowed_domains if allowed_domains is not None else [ ]
			self.vector_store_ids = vector_store_ids if vector_store_ids is not None else [ ]
			self.tool_objects = [ ]
			for selected_tool in self.tools:
				if isinstance( selected_tool, str ):
					self.tool_name = selected_tool
					self.tool_settings = { }
				elif isinstance( selected_tool, dict ):
					self.tool_settings = selected_tool.copy( )
					self.tool_name = self.tool_settings.pop( 'type', '' )
				else:
					throw_if( 'native_tool', selected_tool )
					self.tool_objects.append( selected_tool )
					continue

				throw_if( 'tool_name', self.tool_name )
				if self.tool_name == 'web_search':
					if self.allowed_domains:
						self.tool_settings.setdefault( 'allowed_domains', self.allowed_domains )
					self.tool_objects.append( web_search( **self.tool_settings ) )
				elif self.tool_name == 'x_search':
					self.tool_objects.append( x_search( **self.tool_settings ) )
				elif self.tool_name == 'collections_search':
					self.tool_settings.setdefault( 'collection_ids', self.vector_store_ids )
					throw_if( 'vector_store_ids', self.tool_settings[ 'collection_ids' ] )
					self.tool_objects.append( collections_search( **self.tool_settings ) )
				elif self.tool_name == 'code_execution':
					self.tool_objects.append( code_execution( **self.tool_settings ) )

			return self.tool_objects
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_tools( self, **args ) -> List[ Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def build_response_format( self, format: Any=None, response_schema: Any=None ) -> Any:
		"""Build response format.
		
		Purpose:
			Builds the provider response-format value for plain text, JSON object, or
			schema-constrained output.
		
		Args:
			format (Any): Requested response-format selection or provider configuration. Defaults to None.
			response_schema (Any): Optional JSON schema or Pydantic model. Defaults to None.
		
		Returns:
			Any: Provider-ready response-format value or None.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if format not in ( None, '' ):
				throw_if( 'response_format', format )
			if format == 'json_schema':
				throw_if( 'response_schema', response_schema )
			self.response_format = format
			self.response_schema = response_schema
			if self.response_format is None or self.response_format == '':
				return None

			if self.response_format == 'text':
				return None

			if self.response_format == 'json_object':
				return 'json_object'

			if self.response_format == 'json_schema':
				if isinstance( self.response_schema, dict ):
					return chat_pb2.ResponseFormat(
						format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
						schema=json.dumps( self.response_schema ) )
				return self.response_schema

			return self.response_format
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_response_format( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def build_chat( self, model: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None, store: bool = False, include: Optional[ List[ str ] ]=None, tools: Optional[ List[ Any ] ]=None, allowed_domains: Optional[ List[ str ] ]=None, vector_store_ids: Optional[ List[ str ] ]=None, max_tools: int=0, tool_choice: Optional[ str ]='', is_parallel: bool = False, previous_id: Optional[ str ]='', reasoning: Optional[ str ]='', format: Any=None, response_schema: Any=None ) -> Any:
		"""Build provider chat.
		
		Purpose:
			Builds the xAI chat object from arguments assigned to object members and
			provider-native tool and response-format configuration.
		
		Args:
			model (str): Required Grok model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Probability mass from 0 to 1, or None for the model default. Defaults to None.
			frequency (float): Frequency penalty from -2 to 2. Defaults to 0.0.
			presence (float): Presence penalty from -2 to 2. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			stops (Optional[List[str]]): Stop sequences. Defaults to None.
			store (bool): Indicates whether xAI stores request messages. Defaults to False.
			include (Optional[List[str]]): Optional provider response inclusions. Defaults to None.
			tools (Optional[List[Any]]): Selected tools. Defaults to None.
			allowed_domains (Optional[List[str]]): Domains permitted for Web Search. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
			max_tools (int): Maximum server-side tool turns. Defaults to 0.
			tool_choice (Optional[str]): Tool-selection mode. Defaults to ''.
			is_parallel (bool): Indicates whether parallel tool calls are enabled. Defaults to False.
			previous_id (Optional[str]): Previous stored response identifier. Defaults to ''.
			reasoning (Optional[str]): Reasoning-effort level. Defaults to ''.
			format (Any): Response-format selection or provider configuration. Defaults to None.
			response_schema (Any): Optional structured-output schema. Defaults to None.
		
		Returns:
			Any: Configured xAI chat object.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'sampling', ( temperature, top_p, max_tokens, frequency, presence, store, previous_id, include ) )
			if tool_choice not in ( None, '' ):
				throw_if( 'tool_choice', ( tool_choice, self.choice_options ) )
			if reasoning not in ( None, '' ):
				throw_if( 'reasoning', ( reasoning, self.reasoning_options ) )
			throw_if( 'max_tools', max_tools )
			throw_if( 'is_parallel', is_parallel )
			if stops is not None and stops != [ ]:
				throw_if( 'stops', stops )
			throw_if( 'model', model )
			self.model = model
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.stops = stops if stops is not None else [ ]
			self.store_messages = store
			self.include = include if include is not None else [ ]
			self.max_tools = max_tools
			self.tool_choice = tool_choice
			self.parallel_tools = is_parallel
			self.previous_id = previous_id
			self.previous_response_id = previous_id
			self.reasoning = reasoning
			self.response_format = format
			self.response_schema = response_schema
			self.tools = tools
			self.allowed_domains = allowed_domains
			self.vector_store_ids = vector_store_ids
			return self.create_chat( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_chat( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def create_chat( self ) -> Any:
		"""Construct the chat from the selected model, sampling settings and tools.

		Purpose:
			Construct the chat from the selected model, sampling settings and tools. Use the validated request state shared by the calling operations.

		Returns:
			Any: Native xAI chat session.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.response_format = self.build_response_format( self.response_format, self.response_schema )
			self.build_tools( self.tools, self.allowed_domains, self.vector_store_ids )
			self.chat_values = { 'model': self.model, 'store_messages': self.store_messages, }
			if self.frequency_penalty:
				self.chat_values[ 'frequency_penalty' ] = self.frequency_penalty
			if self.presence_penalty:
				self.chat_values[ 'presence_penalty' ] = self.presence_penalty
			if self.temperature is not None:
				self.chat_values[ 'temperature' ] = self.temperature
			
			if self.top_percent is not None:
				self.chat_values[ 'top_p' ] = self.top_percent

			if self.max_output_tokens:
				self.chat_values[ 'max_tokens' ] = self.max_output_tokens
			
			if self.stops:
				self.chat_values[ 'stop' ] = self.stops
			
			if self.include:
				self.chat_values[ 'include' ] = self.include
			
			if self.tool_objects:
				self.chat_values[ 'tools' ] = self.tool_objects
			
			if self.max_tools > 0:
				self.chat_values[ 'max_turns' ] = self.max_tools
			
			if self.tool_choice:
				self.chat_values[ 'tool_choice' ] = self.tool_choice
			
			if self.tool_objects:
				self.chat_values[ 'parallel_tool_calls' ] = self.parallel_tools
			
			if self.previous_response_id:
				self.chat_values[ 'previous_response_id' ] = self.previous_response_id
			
			if self.reasoning:
				self.chat_values[ 'reasoning_effort' ] = self.reasoning
			
			if self.response_format is not None:
				self.chat_values[ 'response_format' ] = self.response_format
			
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( **self.chat_values )
			return self.chat
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'create_chat( self ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def append_context( self, context: Optional[ List[ Dict[ str, Any ] ] ]=None ) -> None:
		"""Append conversation context.
		
		Purpose:
			Appends valid system, user, and assistant history messages to the current xAI chat.
		
		Args:
			context (Optional[List[Dict[str, Any]]]): Prior conversation messages. Defaults to None.
		
		Returns:
			None: This method updates the current chat.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if context is not None and context != [ ]:
				throw_if( 'context', context )
			self.context = context if context is not None else [ ]
			for item in self.context:
				throw_if( 'context_message', item )
				
				self.role = item[ 'role' ]
				self.message_content = item[ 'content' ]
				
				if self.role == 'system':
					self.chat.append( system( self.message_content ) )
					continue
				
				if self.role == 'user':
					self.chat.append( user( self.message_content ) )
					continue
				
				if self.role == 'assistant':
					self.chat.append( assistant( self.message_content ) )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'append_context( self, **args ) -> None:'
			Logger( ).write( exception )
			raise exception
	
	def get_output_text( self ) -> str:
		"""Get output text.
		
		Purpose:
			Extracts generated text from the latest xAI response.
		
		Returns:
			str: Generated response text or an empty string.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.output_text = ''
			if self.response is None:
				return self.output_text
			
			self.response_content = self.response.content
			if self.response_content:
				self.output_text = self.response_content
			
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def generate_text( self, prompt: str, model: str, temperature: Optional[ float ]=None, format: Any=None, top_p: Optional[ float ]=None, frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None, store: bool = False, stream: bool = False, instruct: Optional[ str ]='', reasoning: Optional[ str ]='', include: Optional[ List[ str ] ]=None, tools: Optional[ List[ Any ] ]=None, allowed_domains: Optional[ List[ str ] ]=None, previous_id: Optional[ str ]='', tool_choice: Optional[ str ]='', is_parallel: bool = False, context: Optional[ List[ Dict[ str, Any ] ] ]=None, vector_store_ids: Optional[ List[ str ] ]=None, max_tools: int=0, response_schema: Any=None, stream_handler: Any=None, background: bool=False ) -> str:
		"""Generate text.
		
		Purpose:
			Executes synchronous or streaming Grok text generation using a required prompt,
			required model, optional conversation history, provider-native server-side tools,
			stored-response continuation, structured output, and reasoning configuration.
		
		Args:
			prompt (str): Required user prompt.
			model (str): Required Grok model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			format (Any): Response-format selection or provider configuration. Defaults to None.
			top_p (Optional[float]): Probability mass from 0 to 1, or None for the model default. Defaults to None.
			frequency (float): Frequency penalty from -2 to 2. Defaults to 0.0.
			presence (float): Presence penalty from -2 to 2. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			stops (Optional[List[str]]): Stop sequences. Defaults to None.
			store (bool): Indicates whether xAI stores request messages. Defaults to False.
			stream (bool): Indicates whether streaming is enabled. Defaults to False.
			instruct (Optional[str]): Optional system instruction. Defaults to ''.
			reasoning (Optional[str]): Optional reasoning-effort level. Defaults to ''.
			include (Optional[List[str]]): Optional provider response inclusions. Defaults to None.
			tools (Optional[List[Any]]): Selected server-side tools. Defaults to None.
			allowed_domains (Optional[List[str]]): Domains permitted for Web Search. Defaults to None.
			previous_id (Optional[str]): Previous stored response identifier. Defaults to ''.
			tool_choice (Optional[str]): Tool-selection mode. Defaults to ''.
			is_parallel (bool): Indicates whether parallel tool calls are enabled. Defaults to False.
			context (Optional[List[Dict[str, Any]]]): Prior conversation messages. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
			max_tools (int): Maximum server-side tool turns. Defaults to 0.
			response_schema (Any): Optional structured-output schema. Defaults to None.
			background (bool): Only False is supported by synchronous and streaming chat. Defaults to False.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated response text.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'stream', stream )
			if stream_handler is not None:
				throw_if( 'stream_handler', stream_handler )
			throw_if( 'background', background )
			throw_if( 'prompt', prompt )
			throw_if( 'sampling', ( temperature, top_p, max_tokens, frequency, presence, store, previous_id, include ) )
			if tool_choice not in ( None, '' ):
				throw_if( 'tool_choice', ( tool_choice, self.choice_options ) )
			if reasoning not in ( None, '' ):
				throw_if( 'reasoning', ( reasoning, self.reasoning_options ) )
			throw_if( 'max_tools', max_tools )
			throw_if( 'is_parallel', is_parallel )
			if stops is not None and stops != [ ]:
				throw_if( 'stops', stops )
			throw_if( 'model', model )
			self.prompt = prompt
			self.stream = stream
			self.instructions = instruct
			self.background = background
			self.stream_handler = stream_handler
			self.context = context
			self.response = None
			self.output_text = ''
			self.usage = None
			self.parts = [ ]
			self.model = model
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.stops = stops if stops is not None else [ ]
			self.store_messages = store
			self.include = include if include is not None else [ ]
			self.tools = tools
			self.allowed_domains = allowed_domains
			self.vector_store_ids = vector_store_ids
			self.max_tools = max_tools
			self.tool_choice = tool_choice
			self.parallel_tools = is_parallel
			self.previous_id = previous_id
			self.reasoning = reasoning
			self.response_format = format
			self.response_schema = response_schema
			self.previous_response_id = self.previous_id
			self.create_chat( )
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			if not self.previous_response_id:
				self.append_context( self.context )
			self.chat.append( user( self.prompt ) )
			if self.stream:
				for response, chunk in self.chat.stream( ):
					self.response = response
					self.chunk_content = chunk.content
					
					if not self.chunk_content:
						continue
					self.parts.append( self.chunk_content )
					if self.stream_handler is not None:
						self.stream_handler( self.chunk_content )
				
				self.output_text = ''.join( self.parts )
				if not self.output_text:
					self.output_text = self.get_output_text( )
				
				if self.response is not None:
					self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
					self.previous_response_id = self.previous_id
				
				return self.output_text
			
			self.response = self.chat.sample( )
			self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
			self.previous_response_id = self.previous_id
			return self.get_output_text( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'generate_text( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def get_usage( self ) -> Any:
		"""Get usage.
		
		Purpose:
			Returns usage metadata from the latest xAI response.
		
		Returns:
			Any: Provider usage metadata or None when unavailable.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if self.response is None:
				return None
			
			self.usage = self.response.usage
			return self.usage
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'get_usage( self ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Chat wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'model', 'prompt',
			'temperature', 'top_percent', 'frequency_penalty', 'presence_penalty',
			'max_output_tokens', 'stops', 'store_messages', 'stream', 'response_format',
			'response_schema', 'context', 'instructions', 'include', 'tool_choice', 'previous_id',
			'previous_response_id', 'parallel_tools', 'max_tools', 'tools', 'tool_objects',
			'reasoning', 'allowed_domains', 'vector_store_ids', 'output_text', 'response', 'usage',
			'collections', 'files', 'model_options', 'include_options', 'tool_options',
			'choice_options', 'format_options', 'reasoning_options', 'modality_options',
			'media_options', 'supports_reasoning_model', 'build_tools', 'build_response_format',
			'build_chat', 'append_context', 'get_output_text', 'generate_text', 'get_usage', ]

class Images( Grok ):
	"""Provide Grok image workflow support.
	
	Purpose:
		Provides image generation, image editing, and image analysis through the xAI Python
		SDK. The class assigns accepted arguments to object members, constructs provider-native
		image or multimodal-chat requests, executes the selected operation, and extracts image
		URLs, decoded image bytes, or analysis text from provider responses.
	
	Attributes:
		client (Optional[Client]): xAI SDK client.
		chat (Any): Multimodal chat used for image analysis.
		model (str): Grok model used by the current operation.
		prompt (str): Prompt used by the current operation.
		number (int): Image count from 1 to 10.
		aspect_ratio (str): Requested output-image aspect ratio.
		image_path (str): Local source-image path.
		image_url (str): Provider-ready source-image URL or data URI.
		detail (str): Image-detail level used for analysis.
		response (Any): Latest xAI response.
		output (Any): Extracted image output or collection of outputs.
		output_text (str): Text extracted from an image-analysis response.
		encoded_image (str): Base64 payload used in a local image URL.
		file_path (str): Source image path on disk.
		image_data (bytes): Unencoded bytes of the source image.
		image_response (Any): Individual image result currently being decoded.
		mime_type (str): Media type inferred from the file extension.
		outputs (List[Any]): Decoded batch results in provider order.
		quality (str): Requested rendering quality.
		request (Dict[str, Any]): Arguments for the current SDK operation.
		resolution (str): Requested image resolution.
		response_content (str): Text received from the native chat response.
		response_format (str): Requested output representation.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
	"""
	encoded_image: str
	file_path: str
	image_data: bytes
	image_response: Any
	mime_type: str
	outputs: List[ Any ]
	response_content: str
	response_format: str
	suffix: str
	client: Optional[ Client ]
	chat: Any
	model: str
	prompt: str
	number: int
	aspect_ratio: str
	image_path: str
	image_url: str
	detail: str
	response: Any
	output: Any
	output_text: str
	resolution: str
	quality: str
	request: Dict[ str, Any ]
	
	def __init__( self, model: str = 'grok-imagine-image' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes Grok image configuration and runtime state without executing a provider
			request.
		
		Args:
			model (str): Default Grok image-generation model. Defaults to 'grok-imagine-image'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.model = model
		self.prompt = ''
		self.number = 1
		self.aspect_ratio = 'auto'
		self.image_path = ''
		self.image_url = ''
		self.file_path = ''
		self.detail = 'auto'
		self.response = None
		self.output = None
		self.output_text = ''
		self.outputs = [ ]
		self.encoded_image = ''
		self.mime_type = ''
		self.image_data = b''
		self.response_content = ''
		self.response_format = 'url'
		self.resolution = 'auto'
		self.quality = 'auto'
		self.request = { }
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Get image-generation model options.
		
		Purpose:
			Returns Grok models exposed for image generation and editing.
		
		Returns:
			List[str]: Supported Grok image model identifiers.
		"""
		return cfg.GROK_GENERATION.copy( )
	
	@property
	def analysis_model_options( self ) -> List[ str ]:
		"""Get image-analysis model options.
		
		Purpose:
			Returns Grok multimodal models exposed for image understanding.
		
		Returns:
			List[str]: Supported Grok image-analysis model identifiers.
		"""
		return cfg.GROK_ANALYSIS.copy( )
	
	@property
	def aspect_options( self ) -> List[ str ]:
		"""Get aspect-ratio options.
		
		Purpose:
			Returns output-image aspect ratios exposed by the wrapper.
		
		Returns:
			List[str]: Supported aspect-ratio values.
		"""
		return [ 'auto', '1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '2:1', '1:2', '19.5:9',
			'9:19.5', '20:9', '9:20', ]
	
	@property
	def size_options( self ) -> List[ str ]:
		"""Get image-size options.
		
		Purpose:
			Returns an automatic size selection because the xAI Python SDK image request does
			not expose an independent pixel-size parameter.
		
		Returns:
			List[str]: Available image-size selections.
		"""
		return [ 'auto', '1k', '2k', ]
	
	@property
	def quality_options( self ) -> List[ str ]:
		"""Get image-quality options.
		
		Purpose:
			Returns model-based quality selections exposed by the application.
		
		Returns:
			List[str]: Available image-quality selections.
		"""
		return [ 'auto', 'low', 'medium', ]
	
	@property
	def style_options( self ) -> List[ str ]:
		"""Get image-style options.
		
		Purpose:
			Returns an empty collection because xAI image style is controlled through the
			prompt rather than a separate request argument.
		
		Returns:
			List[str]: Empty style-option collection.
		"""
		return [ ]
	
	@property
	def format_options( self ) -> List[ str ]:
		"""Get response-format options.
		
		Purpose:
			Returns image response representations that may be returned by the xAI SDK.
		
		Returns:
			List[str]: Supported response representations.
		"""
		return [ 'url', 'b64_json', ]
	
	@property
	def mime_options( self ) -> List[ str ]:
		"""Get source-image MIME-type options.
		
		Purpose:
			Returns MIME types supported for local source images converted to data URIs.
		
		Returns:
			List[str]: Supported source-image MIME types.
		"""
		return [ 'image/jpeg', 'image/png', 'image/webp', ]
	
	@property
	def detail_options( self ) -> List[ str ]:
		"""Get image-detail options.
		
		Purpose:
			Returns multimodal image-detail levels exposed for image analysis.
		
		Returns:
			List[str]: Supported image-detail values.
		"""
		return [ 'auto', 'low', 'high', ]
	
	@property
	def modality_options( self ) -> List[ str ]:
		"""Get response-modality options.
		
		Purpose:
			Returns image and text modalities represented by the wrapper operations.
		
		Returns:
			List[str]: Supported modality values.
		"""
		return [ 'image', 'text', ]
	
	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Returns an empty collection because xAI image operations do not use response include
			paths.
		
		Returns:
			List[str]: Empty include-option collection.
		"""
		return [ ]
	
	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns an empty collection because direct xAI image operations do not use chat
			server-side tools.
		
		Returns:
			List[str]: Empty tool-option collection.
		"""
		return [ ]
	
	@property
	def choice_options( self ) -> List[ str ]:
		"""Get tool-choice options.
		
		Purpose:
			Returns an empty collection because direct xAI image operations do not use tool
			selection.
		
		Returns:
			List[str]: Empty tool-choice collection.
		"""
		return [ ]
	
	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get reasoning options.
		
		Purpose:
			Returns an empty collection because image-generation reasoning is managed by the
			selected image model.
		
		Returns:
			List[str]: Empty reasoning-option collection.
		"""
		return [ ]
	
	def get_mime_type( self, path: str ) -> str:
		"""Get image MIME type.
		
		Purpose:
			Determines the MIME type of a required local source image from its file extension.
		
		Args:
			path (str): Required local image path.
		
		Returns:
			str: Source-image MIME type.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			self.image_path = path
			return self.resolve_image_type( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def resolve_image_type( self ) -> str:
		"""Identify the selected image type by file extension.

		Purpose:
			Identify the selected image type by file extension. Use the validated request state shared by the calling operations.

		Returns:
			str: Supported image MIME type.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.suffix = Path( self.image_path ).suffix.lower( )
			if self.suffix in [ '.jpg', '.jpeg', ]:
				self.mime_type = 'image/jpeg'
			elif self.suffix == '.png':
				self.mime_type = 'image/png'
			elif self.suffix == '.webp':
				self.mime_type = 'image/webp'
			else:
				self.mime_type = ''
			
			throw_if( 'mime_type', self.mime_type )
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'resolve_image_type( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def build_image_url( self, path: str ) -> str:
		"""Build source-image data URI.
		
		Purpose:
			Reads a required local source image and converts it into a provider-ready base64
			data URI.
		
		Args:
			path (str): Required local image path.
		
		Returns:
			str: Provider-ready image data URI.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			self.image_path = path
			self.file_path = path
			return self.encode_local_image( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'build_image_url( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def encode_local_image( self ) -> str:
		"""Encode the selected image as a data URL.

		Purpose:
			Encode the selected image as a data URL. Use the validated request state shared by the calling operations.

		Returns:
			str: MIME-qualified Base64 data URL.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.resolve_image_type( )
			with open( self.image_path, 'rb' ) as source:
				self.image_data = source.read( )
			
			throw_if( 'image_data', self.image_data )
			self.encoded_image = base64.b64encode( self.image_data ).decode( 'utf-8' )
			self.image_url = f'data:{self.mime_type};base64,{self.encoded_image}'
			return self.image_url
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'encode_local_image( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def extract_image_output( self, response: Any ) -> Any:
		"""Extract image output.
		
		Purpose:
			Extracts an image URL or decoded image bytes from a required xAI image response.
		
		Args:
			response (Any): Required xAI image response.
		
		Returns:
			Any: Image URL or decoded image bytes according to the selected response format.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'response', response )
			self.image_response = response
			if self.response_format == 'b64_json':
				self.output = self.image_response.image
				throw_if( 'image_data', self.output )
			else:
				self.output = self.image_response.url
				throw_if( 'image_url', self.output )
			return self.output
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'extract_image_output( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def generate( self, prompt: str, model: str, number: int = 1, aspect_ratio: str = 'auto' , resolution: str = 'auto', quality: str = 'auto', response_format: str = 'url' ) -> Any:
		"""Generate images.
		
		Purpose:
			Generates one or more images from a required prompt using a required Grok image
			model and optional output aspect ratio.
		
		Args:
			prompt (str): Required image-generation prompt.
			model (str): Required Grok image model.
			number (int): Image count from 1 to 10. Defaults to 1.
			resolution (str): Optional provider image resolution; auto omits the setting. Defaults to 'auto'.
			quality (str): Optional provider quality; auto omits the setting. Defaults to 'auto'.
			response_format (str): URL or base64 image output. Defaults to 'url'.
			aspect_ratio (str): Output-image aspect ratio. Defaults to 'auto'.
		
		Returns:
			Any: Generated image output or collection of image outputs.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			throw_if( 'image_options', ( model, number, aspect_ratio, resolution, quality, response_format ) )
			self.prompt = prompt
			self.model = model
			self.number = number
			self.aspect_ratio = aspect_ratio
			self.resolution = resolution
			self.quality = quality
			self.response_format = response_format
			self.response = None
			self.output = None
			self.outputs = [ ]
			self.request = { 'prompt': self.prompt, 'model': self.model }
			if self.aspect_ratio != 'auto':
				self.request[ 'aspect_ratio' ] = self.aspect_ratio
			if self.resolution != 'auto':
				self.request[ 'resolution' ] = self.resolution
			if self.quality != 'auto':
				self.request[ 'quality' ] = self.quality
			if self.response_format == 'b64_json':
				self.request[ 'image_format' ] = 'base64'
			self.client = Client( api_key=self.api_key, timeout=self.timeout )
			if self.number > 1:
				self.request[ 'n' ] = self.number
				self.response = self.client.image.sample_batch( **self.request )
				self.outputs = [ self.extract_image_output( item ) for item in self.response ]
				self.output = self.outputs
				return self.output

			self.response = self.client.image.sample( **self.request )
			return self.extract_image_output( self.response )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'generate( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def analyze( self, prompt: str, path: str, model: str, detail: str='auto' ) -> str:
		"""Analyze an image.
		
		Purpose:
			Analyzes a required local image using a required Grok multimodal model and returns
			the generated textual analysis.
		
		Args:
			prompt (str): Required image-analysis prompt.
			path (str): Required local image path.
			model (str): Required Grok multimodal model.
			detail (str): Image-detail level. Defaults to 'auto'.
		
		Returns:
			str: Generated image-analysis text.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'detail', ( detail, self.detail_options ) )
			throw_if( 'prompt', prompt )
			throw_if( 'path', path )
			throw_if( 'model', model )
			self.prompt = prompt
			self.image_path = path
			self.file_path = path
			self.model = model
			self.detail = detail
			self.encode_local_image( )
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( model=self.model, )
			self.chat.append( user( self.prompt, image( self.image_url, detail=self.detail, ), ) )
			self.response = self.chat.sample( )
			self.response_content = self.response.content
			self.output_text = self.response_content or ''
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'analyze( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def edit( self, prompt: str, model: str, path: str = '', image_url: str = '', aspect_ratio: str = 'auto', number: int = 1 , resolution: str = 'auto', quality: str = 'auto', response_format: str = 'url' ) -> Any:
		"""Edit an image.
		
		Purpose:
			Edits a required source image using a required prompt and Grok image model. The
			source may be supplied as a local path or public image URL.
		
		Args:
			prompt (str): Required image-editing instruction.
			model (str): Required Grok image model.
			path (str): Optional local source-image path. Defaults to ''.
			image_url (str): Optional public source-image URL. Defaults to ''.
			resolution (str): Optional provider image resolution; auto omits the setting. Defaults to 'auto'.
			quality (str): Optional provider quality; auto omits the setting. Defaults to 'auto'.
			response_format (str): URL or base64 image output. Defaults to 'url'.
			aspect_ratio (str): Optional output-image aspect ratio. Defaults to 'auto'.
			number (int): Number of edited images requested. Defaults to 1.
		
		Returns:
			Any: Edited image output or collection of edited-image outputs.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			throw_if( 'image_source', ( path, image_url ) )
			throw_if( 'image_options', ( model, number, aspect_ratio, resolution, quality, response_format ) )
			self.prompt = prompt
			self.model = model
			self.image_path = path
			self.file_path = path
			self.image_url = image_url
			self.aspect_ratio = aspect_ratio
			self.number = number
			if not self.image_url:
				self.encode_local_image( )
			
			self.resolution = resolution
			self.quality = quality
			self.response_format = response_format
			self.response = None
			self.output = None
			self.outputs = [ ]
			self.request = { 'prompt': self.prompt, 'model': self.model }
			if self.aspect_ratio != 'auto':
				self.request[ 'aspect_ratio' ] = self.aspect_ratio
			if self.resolution != 'auto':
				self.request[ 'resolution' ] = self.resolution
			if self.quality != 'auto':
				self.request[ 'quality' ] = self.quality
			if self.response_format == 'b64_json':
				self.request[ 'image_format' ] = 'base64'
			self.request[ 'image_url' ] = self.image_url
			self.client = Client( api_key=self.api_key, timeout=self.timeout )
			if self.number > 1:
				self.request[ 'n' ] = self.number
				self.response = self.client.image.sample_batch( **self.request )
				self.outputs = [ self.extract_image_output( item ) for item in self.response ]
				self.output = self.outputs
				return self.output

			self.response = self.client.image.sample( **self.request )
			return self.extract_image_output( self.response )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'edit( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Images wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'model', 'prompt', 'number',
			'aspect_ratio', 'image_path', 'image_url', 'file_path', 'detail', 'response', 'output',
			'outputs', 'output_text', 'mime_type', 'model_options', 'analysis_model_options',
			'aspect_options', 'size_options', 'quality_options', 'style_options', 'format_options',
			'mime_options', 'detail_options', 'modality_options', 'include_options',
			'tool_options',
			'choice_options', 'reasoning_options', 'get_mime_type', 'build_image_url',
			'extract_image_output', 'generate', 'analyze', 'edit', ]

class Files( Grok ):
	"""Provide xAI file-management and file-analysis workflows.
	
	Purpose:
		Provides file upload, listing, retrieval, content download, deletion, summarization,
		question answering, and file surveying through the xAI Files and Chat APIs. The class
		assigns accepted arguments to object members before constructing provider requests and
		returns stable application-facing metadata, content, and generated text.
	
	Attributes:
		client (Optional[Client]): xAI SDK client used for file-enabled chat requests.
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		file_path (str): Local file path used by the current operation.
		file_name (str): Filename assigned during upload.
		file_id (str): xAI file identifier used by the current operation.
		file_ids (List[str]): File identifiers retained by the wrapper.
		purpose (str): Compatibility purpose value stored with uploaded files.
		expires_after (int): Optional file-expiration duration in seconds.
		model (str): Grok model used for file analysis.
		prompt (str): Prompt used by the current file-analysis request.
		instructions (str): Optional system instruction.
		temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default.
		top_percent (Optional[float]): Probability mass from 0 to 1, or None for the model default.
		frequency_penalty (float): Frequency penalty from -2 to 2.
		presence_penalty (float): Presence penalty from -2 to 2.
		max_output_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default.
		store_messages (bool): Indicates whether xAI stores chat messages.
		stream (bool): Indicates whether response streaming is enabled.
		include (List[str]): Optional xAI streaming inclusions.
		previous_id (str): Previous stored response identifier.
		response (Any): Latest provider response.
		file_content (Any): Latest downloaded file content.
		output_text (str): Text extracted from the latest file-analysis response.
		limit (int): Maximum number of files requested by a list operation.
		pagination_token (str): Pagination token supplied to a list operation.
		next_token (str): Pagination token returned by the latest list operation.
		documents (Dict[str, str]): Configured document labels mapped to file identifiers.
		chat (Any): Native chat session for the active request.
		chat_values (Dict[str, Any]): Keyword arguments for native chat creation.
		chunk_content (str): Latest incremental text from a streaming response.
		content_text (str): Text extracted from the downloaded document.
		download_format (str): File download format preference.
		file_data (List[Dict[str, Any]]): Unmodified records from the latest listing.
		headers (Dict[str, str]): Authorization headers for the current request.
		max_chars (int): Preview length limit, with zero requesting full text.
		metadata (Dict[str, Any]): Metadata of the selected file.
		params (Dict[str, Any]): Query or form fields for the current HTTP request.
		parts (List[str]): Streamed text fragments in arrival order.
		payload (Dict[str, Any]): JSON response for the latest file list.
		preview (str): Text presented by the file survey.
		previous_response_id (str): Identifier for continuing a stored conversation.
		query_text (str): Question to answer using the selected document.
		response_content (str): Text received from the native chat response.
		results (List[Dict[str, Any]]): Normalized records from the latest page.
		stream_handler (Any): Optional callback receiving each text delta.
		timeout (float): Request deadline in seconds.
	"""
	chat: Any
	chat_values: Dict[ str, Any ]
	chunk_content: str
	content_text: str
	download_format: str
	file_data: List[ Dict[ str, Any ] ]
	headers: Dict[ str, str ]
	max_chars: int
	metadata: Dict[ str, Any ]
	params: Dict[ str, Any ]
	parts: List[ str ]
	payload: Dict[ str, Any ]
	preview: str
	previous_response_id: str
	query_text: str
	response_content: str
	results: List[ Dict[ str, Any ] ]
	stream_handler: Any
	client: Optional[ Client ]
	api_key: str
	base_url: str
	file_path: str
	file_name: str
	file_id: str
	file_ids: List[ str ]
	purpose: str
	expires_after: int
	model: str
	prompt: str
	instructions: str
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: float
	presence_penalty: float
	max_output_tokens: Optional[ int ]
	store_messages: bool
	stream: bool
	include: List[ str ]
	previous_id: str
	response: Any
	file_content: Any
	output_text: str
	limit: int
	pagination_token: str
	next_token: str
	documents: Dict[ str, str ]
	
	def __init__( self, model: str = 'grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI file-management and file-analysis state without executing a
			provider request.
		
		Args:
			model (str): Default Grok model used for file analysis. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.file_path = ''
		self.file_name = ''
		self.file_id = ''
		self.file_ids = [ ]
		self.purpose = 'assistants'
		self.expires_after = 0
		self.model = model
		self.prompt = ''
		self.instructions = ''
		self.temperature = None
		self.top_percent = None
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_output_tokens = 0
		self.store_messages = False
		self.stream = False
		self.include = [ ]
		self.previous_id = ''
		self.previous_response_id = ''
		self.response = None
		self.file_content = None
		self.output_text = ''
		self.limit = 100
		self.pagination_token = ''
		self.next_token = ''
		self.download_format = ''
		self.params = { }
		self.headers = { }
		self.metadata = { }
		self.results = [ ]
		self.parts = [ ]
		self.documents = cfg.GROK_DOCUMENTS.copy( )
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Get file-analysis model options.
		
		Purpose:
			Returns Grok models exposed for file summarization and question answering.
		
		Returns:
			List[str]: Supported Grok model identifiers.
		"""
		return cfg.GROK_TEXT_MODELS.copy( )
	
	@property
	def purpose_options( self ) -> List[ str ]:
		"""Get file-purpose options.
		
		Purpose:
			Returns compatibility purpose values accepted and stored by the xAI Files API.
		
		Returns:
			List[str]: Available file-purpose values.
		"""
		return [ 'assistants', 'batch', 'fine-tune', 'user_data', ]
	
	@property
	def format_options( self ) -> List[ str ]:
		"""Get output-format options.
		
		Purpose:
			Returns the textual output format implemented by file-analysis workflows.
		
		Returns:
			List[str]: Supported output formats.
		"""
		return [ 'text', ]
	
	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns server-side tools that may be used with file-enabled chat requests.
		
		Returns:
			List[str]: Supported server-side tool names.
		"""
		return [ 'code_execution', ]
	
	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Returns optional xAI streaming response inclusions.
		
		Returns:
			List[str]: Supported include values.
		"""
		return [ 'verbose_streaming', ]
	
	def get_headers( self ) -> Dict[ str, str ]:
		"""Get request headers.
		
		Purpose:
			Builds authentication headers for xAI Files API requests.
		
		Returns:
			Dict[str, str]: Provider request headers.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.headers = { 'Authorization': f'Bearer {self.api_key}', }
			return self.headers
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'get_headers( self ) -> Dict[ str, str ]:'
			Logger( ).write( exception )
			raise exception
	
	def normalize_metadata( self, file_data: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Normalize file metadata.
		
		Purpose:
			Converts a required xAI file response into a stable application-facing metadata
			record.
		
		Args:
			file_data (Dict[str, Any]): Required provider file metadata.
		
		Returns:
			Dict[str, Any]: Application-facing file metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_data', file_data )
			file_id = file_data.get( 'id', '' )
			file_name = file_data.get( 'filename', file_data.get( 'name', '' ) )
			
			return { 'id': file_id, 'name': file_name, 'filename': file_name,
				'object': file_data.get( 'object', 'file', ),
				'purpose': file_data.get( 'purpose', '', ),
				'bytes': file_data.get( 'bytes', file_data.get( 'size_bytes', 0, ), ),
				'created_at': file_data.get( 'created_at', None, ),
				'expires_at': file_data.get( 'expires_at', None, ),
				'content_type': file_data.get( 'content_type', '', ),
				'public_url': file_data.get( 'public_url', '', ),
				'public_url_expires_at': file_data.get( 'public_url_expires_at', None, ),
				'metadata': file_data, }
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'normalize_metadata( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def upload( self, file_path: str, file_name: str = '', purpose: str = 'assistants', expires_after: int = 0 ) -> Dict[ str, Any ]:
		"""Upload a file.
		
		Purpose:
			Uploads a required local file to xAI storage with an optional filename,
			compatibility purpose, and expiration duration.
		
		Args:
			file_path (str): Required local file path.
			file_name (str): Optional uploaded filename. Defaults to ''.
			purpose (str): Compatibility purpose value stored with the file. Defaults to 'assistants'.
			expires_after (int): Optional expiration duration in seconds. Defaults to 0.
		
		Returns:
			Dict[str, Any]: Uploaded file metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'purpose', ( purpose, self.purpose_options ) )
			if file_name != '':
				throw_if( 'file_name', file_name )
			throw_if( 'file_path', file_path )
			throw_if( 'expires_after', expires_after )
			self.file_path = file_path
			self.file_name = file_name if file_name != '' else Path( self.file_path ).name
			self.purpose = purpose
			self.expires_after = expires_after
			self.headers = self.get_headers( )
			self.params = { 'purpose': self.purpose, }
			if self.expires_after > 0:
				self.params[ 'expires_after' ] = str( self.expires_after )
			
			with open( self.file_path, 'rb' ) as source:
				self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}'
				                                    f'/files'), headers=self.headers,
					data=self.params, files={ 'file': (self.file_name, source,), },
					timeout=self.timeout, )
			
			self.response.raise_for_status( )
			self.metadata = self.response.json( )
			self.file_id = self.metadata[ 'id' ]
			return self.normalize_metadata( self.metadata )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def list( self, limit: int=100, pagination_token: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List files.
		
		Purpose:
			Lists uploaded xAI files using an optional result limit and pagination token.
		
		Args:
			limit (int): Maximum number of files requested. Defaults to 100.
			pagination_token (str): Optional pagination token. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing file metadata records.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'limit', limit )
			if pagination_token != '':
				throw_if( 'pagination_token', pagination_token )
			self.limit = limit
			self.pagination_token = pagination_token
			self.headers = self.get_headers( )
			self.params = { 'limit': self.limit, }
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files'),
				headers=self.headers, params=self.params, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.payload = self.response.json( )
			self.file_data = self.payload.get( 'data', [ ], )
			self.next_token = self.payload.get( 'pagination_token' ) or ''
			self.results = [ self.normalize_metadata( item ) for item in self.file_data ]
			self.file_ids = [ item.get( 'id', '', ) for item in self.results if item.get( 'id', '', ) ]
			return self.results
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def list_files( self, limit: int=100, pagination_token: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List files.
		
		Purpose:
			Provides the application-compatible alias for xAI file listing.
		
		Args:
			limit (int): Maximum number of files requested. Defaults to 100.
			pagination_token (str): Optional pagination token. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing file metadata records.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.limit = limit
			self.pagination_token = pagination_token
			return self.list( self.limit, self.pagination_token )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'list_files( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def retrieve( self, file_id: str ) -> Dict[ str, Any ]:
		"""Retrieve file metadata.
		
		Purpose:
			Retrieves metadata for a required xAI file identifier.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			Dict[str, Any]: Application-facing file metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			return self.read_file_metadata( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def read_file_metadata( self ) -> Dict[ str, Any ]:
		"""Retrieve the selected file record.

		Purpose:
			Retrieve the selected file record. Use the validated request state shared by the calling operations.

		Returns:
			Dict[str, Any]: Normalized provider metadata.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.headers = self.get_headers( )
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.metadata = self.response.json( )
			return self.normalize_metadata( self.metadata )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'read_file_metadata( self ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def extract( self, file_id: str ) -> bytes:
		"""Download file content.
		
		Purpose:
			Downloads the original content of a required xAI file.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			return self.read_file_content( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'extract( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def read_file_content( self ) -> bytes:
		"""Download the selected file.

		Purpose:
			Download the selected file. Use the validated request state shared by the calling operations.

		Returns:
			bytes: Original file content.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.headers = self.get_headers( )
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}/content'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.file_content = self.response.content
			return self.file_content
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'read_file_content( self ) -> bytes:'
			Logger( ).write( exception )
			raise exception
	
	def download( self, file_id: str ) -> bytes:
		"""Download file content.
		
		Purpose:
			Provides the application-compatible alias for xAI file-content download.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			return self.read_file_content( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'download( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception
	
	def content( self, file_id: str ) -> bytes:
		"""Get file content.
		
		Purpose:
			Provides the application-compatible alias for xAI file-content retrieval.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			return self.read_file_content( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'content( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception
	
	def delete( self, file_id: str ) -> Dict[ str, Any ]:
		"""Delete a file.
		
		Purpose:
			Deletes a required file from xAI storage.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			Dict[str, Any]: File-deletion result.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			self.headers = self.get_headers( )
			self.response = requests.delete( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			if self.response.content:
				self.metadata = self.response.json( )
			else:
				self.metadata = { 'id': self.file_id, 'deleted': True, 'object': 'file.deleted', }
			
			return { 'id': self.metadata.get( 'id', self.file_id, ),
				'deleted': self.metadata.get( 'deleted', False, ),
				'object': self.metadata.get( 'object', 'file.deleted', ),
				'metadata': self.metadata, }
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def get_output_text( self ) -> str:
		"""Get output text.
		
		Purpose:
			Extracts generated text from the latest xAI file-analysis response.
		
		Returns:
			str: Generated response text or an empty string.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.output_text = ''
			if self.response is None:
				return self.output_text
			
			self.response_content = self.response.content
			if self.response_content:
				self.output_text = self.response_content
			
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def summarize( self, file_id: str, prompt: str, model: str, instruct: str='', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0, store: bool = False, stream: bool = False, include: Optional[ List[ str ] ]=None, previous_id: str='', stream_handler: Any=None ) -> str:
		"""Analyze a file.
		
		Purpose:
			Generates a response to a required prompt using a required xAI file attachment and
			Grok model.
		
		Args:
			file_id (str): Required xAI file identifier.
			prompt (str): Required file-analysis prompt.
			model (str): Required Grok model identifier.
			instruct (str): Optional system instruction. Defaults to ''.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Probability mass from 0 to 1, or None for the model default. Defaults to None.
			frequency (float): Frequency penalty from -2 to 2. Defaults to 0.0.
			presence (float): Presence penalty from -2 to 2. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			store (bool): Indicates whether xAI stores chat messages. Defaults to False.
			stream (bool): Indicates whether response streaming is enabled. Defaults to False.
			include (Optional[List[str]]): Optional streaming response inclusions. Defaults to None.
			previous_id (str): Previous stored response identifier. Defaults to ''.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated file-analysis response.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'sampling', ( temperature, top_p, max_tokens, frequency, presence, store, previous_id, include ) )
			throw_if( 'stream', stream )
			if stream_handler is not None:
				throw_if( 'stream_handler', stream_handler )
			throw_if( 'file_id', file_id )
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.file_id = file_id
			self.prompt = prompt
			self.model = model
			self.instructions = instruct
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.store_messages = store
			self.stream = stream
			self.include = include if include is not None else [ ]
			self.previous_id = previous_id
			self.stream_handler = stream_handler
			return self.run_file_chat( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def run_file_chat( self ) -> str:
		"""Send the file and prompt to the configured model.

		Purpose:
			Send the file and prompt to the configured model. Use the validated request state shared by the calling operations.

		Returns:
			str: Complete answer assembled from a sample or stream.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.previous_response_id = self.previous_id
			self.response = None
			self.output_text = ''
			self.parts = [ ]
			self.chat_values = { 'model': self.model, 'store_messages': self.store_messages, }
			if self.frequency_penalty:
				self.chat_values[ 'frequency_penalty' ] = self.frequency_penalty
			if self.presence_penalty:
				self.chat_values[ 'presence_penalty' ] = self.presence_penalty
			if self.temperature is not None:
				self.chat_values[ 'temperature' ] = self.temperature
			
			if self.top_percent is not None:
				self.chat_values[ 'top_p' ] = self.top_percent

			if self.max_output_tokens:
				self.chat_values[ 'max_tokens' ] = self.max_output_tokens
			
			if self.include:
				self.chat_values[ 'include' ] = self.include
			
			if self.previous_response_id:
				self.chat_values[ 'previous_response_id' ] = self.previous_response_id
			
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( **self.chat_values )
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			self.chat.append( user( self.prompt, file( file_id=self.file_id, ), ) )
			
			if self.stream:
				for response, chunk in self.chat.stream( ):
					self.response = response
					self.chunk_content = chunk.content
					if not self.chunk_content:
						continue
					self.parts.append( self.chunk_content )
					
					if self.stream_handler is not None:
						self.stream_handler( self.chunk_content )
				
				self.output_text = ''.join( self.parts )
				
				if not self.output_text:
					self.output_text = self.get_output_text( )

				if self.response is not None:
					self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
					self.previous_response_id = self.previous_id
				
				return self.output_text
			
			self.response = self.chat.sample( )
			self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
			self.previous_response_id = self.previous_id
			return self.get_output_text( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'run_file_chat( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def search( self, file_id: str, query: str, model: str, instruct: str='', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0, store: bool = False, stream: bool = False, include: Optional[ List[ str ] ]=None, previous_id: str='', stream_handler: Any=None ) -> str:
		"""Search a file.
		
		Purpose:
			Answers a required question using a required xAI file attachment.
		
		Args:
			file_id (str): Required xAI file identifier.
			query (str): Required question about the file.
			model (str): Required Grok model identifier.
			instruct (str): Optional system instruction. Defaults to ''.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Probability mass from 0 to 1, or None for the model default. Defaults to None.
			frequency (float): Frequency penalty from -2 to 2. Defaults to 0.0.
			presence (float): Presence penalty from -2 to 2. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			store (bool): Indicates whether xAI stores chat messages. Defaults to False.
			stream (bool): Indicates whether response streaming is enabled. Defaults to False.
			include (Optional[List[str]]): Optional streaming response inclusions. Defaults to None.
			previous_id (str): Previous stored response identifier. Defaults to ''.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated answer based on the attached file.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'sampling', ( temperature, top_p, max_tokens, frequency, presence, store, previous_id, include ) )
			throw_if( 'stream', stream )
			if stream_handler is not None:
				throw_if( 'stream_handler', stream_handler )
			throw_if( 'file_id', file_id )
			throw_if( 'query', query )
			throw_if( 'model', model )
			self.file_id = file_id
			self.query_text = query
			self.model = model
			self.instructions = instruct
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.store_messages = store
			self.stream = stream
			self.include = include if include is not None else [ ]
			self.previous_id = previous_id
			self.stream_handler = stream_handler
			self.prompt = ('Answer the following question using the attached file. '
			               'Base the answer on the file content and identify any '
			               'information the file does not provide.\n\n'
			               f'Question: {self.query_text}')
			
			return self.run_file_chat( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def survey( self, file_id: str, max_chars: int = 4000 ) -> Dict[ str, Any ]:
		"""Survey a file.
		
		Purpose:
			Retrieves file metadata and content and returns a bounded textual preview for
			application inspection.
		
		Args:
			file_id (str): Required xAI file identifier.
			max_chars (int): Nonnegative preview length. Zero returns the full text. Defaults to 4000.
		
		Returns:
			Dict[str, Any]: File metadata, preview text, and file identifier.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'max_chars', max_chars )
			throw_if( 'file_id', file_id )
			self.file_id = file_id
			self.max_chars = max_chars
			self.metadata = self.read_file_metadata( )
			self.file_content = self.read_file_content( )
			suffix = Path( self.metadata.get( 'filename', '' ) ).suffix.lower( )
			if suffix == '.pdf':
				with pymupdf.open( stream=self.file_content, filetype='pdf' ) as document:
					self.content_text = '\n'.join( page.get_text( ) for page in document )
			elif suffix == '.docx':
				with zipfile.ZipFile( io.BytesIO( self.file_content ) ) as archive:
					root = ET.fromstring( archive.read( 'word/document.xml' ) )
					self.content_text = '\n'.join( node.text or '' for node in root.iter( '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t' ) )
			elif suffix in ( '.txt', '.md', '.csv', '.json', '.xml', '.html', '.tsv', '.py', '.log' ):
				self.content_text = self.file_content.decode( 'utf-8-sig', errors='replace' )
			else:
				self.content_text = 'Text preview unavailable for this file type.'
			
			if self.max_chars > 0:
				self.preview = self.content_text[ :self.max_chars ]
			else:
				self.preview = self.content_text
			
			return { 'metadata': self.metadata, 'preview': self.preview, 'file_id': self.file_id, }
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Files wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'file_path', 'file_name',
			'file_id', 'file_ids', 'purpose', 'expires_after', 'model', 'prompt', 'instructions',
			'temperature', 'top_percent', 'frequency_penalty', 'presence_penalty',
			'max_output_tokens', 'store_messages', 'stream', 'include', 'previous_id',
			'previous_response_id', 'response', 'file_content', 'output_text', 'limit',
			'pagination_token', 'next_token', 'documents', 'model_options', 'purpose_options',
			'format_options', 'tool_options', 'include_options', 'get_headers',
			'normalize_metadata', 'upload', 'list', 'list_files', 'retrieve', 'extract',
			'download',
			'content', 'delete', 'get_output_text', 'summarize', 'search', 'survey', ]

class TTS( Grok ):
	"""Provide xAI text-to-speech workflow support.
	
	Purpose:
		Provides batch speech synthesis through the xAI Text-to-Speech REST API. The class
		assigns accepted arguments to object members, constructs the provider-native output
		format and request payload, executes the synthesis request, extracts the returned audio,
		and optionally writes the audio bytes to a local file.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		text (str): Text converted to speech.
		language (str): BCP-47 language code used for synthesis.
		voice_id (str): Built-in or custom xAI voice identifier.
		output_format (str | Dict[str, Any]): Requested audio-output configuration.
		codec (str): Requested audio codec.
		speed (float): Speech-speed multiplier from 0.25 to 4.
		optimize_streaming_latency (int): Latency-optimization level.
		text_normalization (bool): Indicates whether written text is normalized before synthesis.
		sample_rate (int): Requested audio sample rate.
		bit_rate (int): Requested MP3 bit rate.
		with_timestamps (bool): Indicates whether character timing metadata is requested.
		audio_path (str): Optional local output path.
		response (Any): Latest HTTP response.
		audio (bytes): Generated audio bytes.
		audio_timestamps (Any): Character timing metadata returned by the provider.
		duration (float): Generated audio duration in seconds.
		content_type (str): MIME type of the generated audio.
		params (Dict[str, Any]): Provider request payload.
		encoded_audio (str): Base64 speech returned in a JSON response.
		filepath (str): Local audio file path.
		output_format_payload (Dict[str, Any]): Codec and rate settings sent for synthesis.
		result (Dict[str, Any]): Parsed speech response including timing information.
		timeout (float): Request deadline in seconds.
	"""
	encoded_audio: str
	filepath: str
	output_format_payload: Dict[ str, Any ]
	result: Dict[ str, Any ]
	api_key: str
	base_url: str
	text: str
	language: str
	voice_id: str
	output_format: str | Dict[ str, Any ]
	codec: str
	speed: float
	optimize_streaming_latency: int
	text_normalization: bool
	sample_rate: int
	bit_rate: int
	with_timestamps: bool
	audio_path: str
	response: Any
	audio: bytes
	audio_timestamps: Any
	duration: float
	content_type: str
	params: Dict[ str, Any ]
	
	def __init__( self ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI text-to-speech configuration and runtime state without executing a
			provider request.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.text = ''
		self.language = 'en'
		self.voice_id = 'eve'
		self.output_format = 'mp3'
		self.codec = 'mp3'
		self.speed = 1.0
		self.optimize_streaming_latency = 0
		self.text_normalization = False
		self.sample_rate = 24000
		self.bit_rate = 128000
		self.with_timestamps = False
		self.audio_path = ''
		self.filepath = ''
		self.response = None
		self.audio = b''
		self.audio_timestamps = None
		self.duration = 0.0
		self.content_type = ''
		self.params = { }
		self.output_format_payload = { }
		self.result = { }
	
	@property
	def voice_options( self ) -> List[ str ]:
		"""Get voice options.
		
		Purpose:
			Returns the standard built-in xAI voices exposed by the wrapper. Custom voice
			identifiers may also be supplied directly to create_speech().
		
		Returns:
			List[str]: Standard built-in xAI voice identifiers.
		"""
		return [ 'eve', 'ara', 'rex', 'sal', 'leo', ]
	
	@property
	def format_options( self ) -> List[ str ]:
		"""Get audio-format options.
		
		Purpose:
			Returns audio codecs supported by the xAI Text-to-Speech API.
		
		Returns:
			List[str]: Supported audio-codec values.
		"""
		return [ 'mp3', 'wav', 'pcm', 'mulaw', 'alaw', ]
	
	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns documented language codes exposed by the xAI Text-to-Speech API.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return [ 'auto', 'en', 'ar-EG', 'ar-SA', 'ar-AE', 'bn', 'zh', 'fr', 'de', 'hi', 'id', 'it',
			'ja', 'ko', 'pt-BR', 'pt-PT', 'ru', 'es-MX', 'es-ES', 'tr', 'vi', ]
	
	@property
	def sample_rate_options( self ) -> List[ int ]:
		"""Get sample-rate options.
		
		Purpose:
			Returns documented audio sample rates supported by xAI speech synthesis.
		
		Returns:
			List[int]: Supported sample rates in hertz.
		"""
		return [ 8000, 16000, 22050, 24000, 44100, 48000, ]
	
	@property
	def bit_rate_options( self ) -> List[ int ]:
		"""Get bit-rate options.
		
		Purpose:
			Returns documented MP3 bit rates supported by xAI speech synthesis.
		
		Returns:
			List[int]: Supported MP3 bit rates in bits per second.
		"""
		return [ 32000, 64000, 96000, 128000, 192000, ]
	
	def build_output_format( self, output_format: str | Dict[ str, Any ] = 'mp3', sample_rate: Optional[ int ] = None, bit_rate: Optional[ int ] = None ) -> Dict[ str, Any ]:
		"""Build output-format configuration.
		
		Purpose:
			Builds the provider-native audio-output configuration from the selected codec,
			sample rate, and MP3 bit rate.
		
		Args:
			output_format (str | Dict[str, Any]): Audio codec or complete provider output
				configuration. Defaults to 'mp3'.
			sample_rate (Optional[int]): Requested audio sample rate. Defaults to None.
			bit_rate (Optional[int]): Requested MP3 bit rate. Defaults to None.
		
		Returns:
			Dict[str, Any]: Provider-ready output-format configuration.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.output_format = output_format
			self.sample_rate = sample_rate
			self.bit_rate = bit_rate
			self.output_format_payload = { }
			if isinstance( self.output_format, dict ):
				self.output_format_payload = self.output_format.copy( )
				self.codec = self.output_format_payload.get( 'codec', 'mp3' )
				if 'sample_rate' in self.output_format_payload:
					throw_if( 'audio_setting', ( 'sample_rate', sample_rate, self.output_format_payload[ 'sample_rate' ] ) )
				if 'bit_rate' in self.output_format_payload:
					throw_if( 'audio_setting', ( 'bit_rate', bit_rate, self.output_format_payload[ 'bit_rate' ] ) )
				self.sample_rate = self.output_format_payload.get( 'sample_rate', self.sample_rate )
				self.bit_rate = self.output_format_payload.get( 'bit_rate', self.bit_rate )
			else:
				self.codec = self.output_format
				self.output_format_payload = { 'codec': self.codec, }
			
			if self.sample_rate is None:
				self.sample_rate = 24000
			if self.bit_rate is None:
				self.bit_rate = 128000

			throw_if( 'codec', ( self.codec, self.format_options ) )

			throw_if( 'sample_rate', ( self.sample_rate, self.sample_rate_options ) )

			self.output_format_payload[ 'codec' ] = self.codec
			self.output_format_payload[ 'sample_rate' ] = self.sample_rate
			
			if self.codec == 'mp3':
				throw_if( 'bit_rate', ( self.bit_rate, self.bit_rate_options ) )

				self.output_format_payload[ 'bit_rate' ] = self.bit_rate
			else:
				self.output_format_payload.pop( 'bit_rate', None, )
			
			return self.output_format_payload
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'build_output_format( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def extract_audio( self ) -> bytes:
		"""Extract generated audio.
		
		Purpose:
			Extracts audio bytes and available response metadata from the latest xAI
			Text-to-Speech response. Both direct binary responses and JSON responses containing
			base64-encoded audio are supported.
		
		Returns:
			bytes: Generated audio bytes.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'response', self.response )
			self.audio = b''
			self.result = { }
			self.audio_timestamps = None
			self.duration = 0.0
			self.content_type = self.response.headers.get( 'Content-Type', '' )
			if 'application/json' in self.content_type.lower( ):
				self.result = self.response.json( )
				self.encoded_audio = self.result.get( 'audio', '', )
				if self.encoded_audio:
					self.audio = base64.b64decode( self.encoded_audio, validate=True )
				
				self.audio_timestamps = self.result.get( 'audio_timestamps', None, )
				self.duration = self.result.get( 'duration', 0.0 ) or 0.0
				self.content_type = self.result.get( 'content_type', self.content_type ) or self.content_type
			else:
				self.audio = self.response.content
			
			throw_if( 'audio', self.audio )
			return self.audio
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'extract_audio( self ) -> bytes:'
			Logger( ).write( exception )
			raise exception
	
	def create_speech( self, text: str, language: str = 'en', voice_id: str = 'eve', output_format: str | Dict[ str, Any ] = 'mp3', speed: float = 1.0, optimize_streaming_latency: int = 0, text_normalization: bool = False, sample_rate: Optional[ int ] = None, bit_rate: Optional[ int ] = None, filepath: str = '', audio_path: str = '', with_timestamps: bool = False ) -> bytes:
		"""Create speech.
		
		Purpose:
			Converts required text into speech through the xAI batch Text-to-Speech endpoint
			using the selected language, built-in or custom voice, output codec, sample rate,
			MP3 bit rate, speed, normalization, latency, and timestamp controls.
		
		Args:
			text (str): Required text converted to speech.
			language (str): BCP-47 language code or auto. Defaults to 'en'.
			voice_id (str): Built-in or custom xAI voice identifier. Defaults to 'eve'.
			output_format (str | Dict[str, Any]): Audio codec or complete provider output
				configuration. Defaults to 'mp3'.
			speed (float): Speech-speed multiplier from 0.25 to 4. Defaults to 1.0.
			optimize_streaming_latency (int): Latency-optimization level. Defaults to 0.
			text_normalization (bool): Indicates whether written text is normalized before
				synthesis. Defaults to False.
			sample_rate (Optional[int]): Requested audio sample rate. Defaults to None.
			bit_rate (Optional[int]): Requested MP3 bit rate. Defaults to None.
			filepath (str): Optional local output path. Defaults to ''.
			audio_path (str): Compatibility alias for the optional local output path. Defaults to ''.
			with_timestamps (bool): Indicates whether character timing metadata is requested. Defaults to False.
		
		Returns:
			bytes: Generated audio bytes.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'language', language )
			throw_if( 'voice_id', voice_id )
			throw_if( 'speed', speed )
			throw_if( 'text_normalization', text_normalization )
			throw_if( 'with_timestamps', with_timestamps )
			throw_if( 'optimize_streaming_latency', optimize_streaming_latency )
			throw_if( 'audio_destination', ( filepath, audio_path ) )
			throw_if( 'speech_text', text )
			self.response = None
			self.audio = b''
			self.result = { }
			self.audio_timestamps = None
			self.duration = 0.0
			self.content_type = ''
			self.text = text
			self.language = language
			self.voice_id = voice_id
			self.output_format = output_format
			self.speed = speed
			self.optimize_streaming_latency = optimize_streaming_latency
			self.text_normalization = text_normalization
			self.sample_rate = sample_rate
			self.bit_rate = bit_rate
			self.filepath = filepath
			self.audio_path = audio_path
			self.with_timestamps = with_timestamps
			
			if not self.filepath:
				self.filepath = self.audio_path
			
			self.audio_path = self.filepath
			self.build_output_format( self.output_format,
				self.sample_rate, self.bit_rate, )
			self.params = { 'text': self.text, 'language': self.language, 'voice_id': self.voice_id,
				'output_format': self.output_format_payload, 'speed': self.speed,
				'optimize_streaming_latency': (self.optimize_streaming_latency),
				'text_normalization': self.text_normalization,
				'with_timestamps': self.with_timestamps, }
			self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}/tts'),
				headers={ 'Authorization': f'Bearer {self.api_key}',
					'Content-Type': 'application/json', }, json=self.params,
				timeout=self.timeout, )
			self.response.raise_for_status( )
			self.audio = self.extract_audio( )
			if self.audio_path:
				with open( self.audio_path, 'wb' ) as target:
					target.write( self.audio )
			
			return self.audio
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'create_speech( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok text-to-speech wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'text', 'language', 'voice_id', 'output_format',
			'codec', 'speed', 'optimize_streaming_latency', 'text_normalization', 'sample_rate',
			'bit_rate', 'with_timestamps', 'audio_path', 'filepath', 'response', 'audio',
			'audio_timestamps', 'duration', 'content_type', 'params', 'voice_options',
			'format_options', 'language_options', 'sample_rate_options', 'bit_rate_options',
			'build_output_format', 'extract_audio', 'create_speech', ]

class Translation( Grok ):
	"""Provide xAI audio-translation workflow support.
	
	Purpose:
		Provides spoken-audio translation by transcribing a required audio file through the
		xAI Speech-to-Text API and translating the resulting transcript through a required
		Grok text model. The class assigns accepted arguments to object members before
		constructing either provider request.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		audio_path (str): Local audio-file path used by the current request.
		file_name (str): Source audio filename.
		mime_type (str): Source audio MIME type.
		source_language (str): Optional language code used for transcript formatting.
		target_language (str): Required translation target language.
		text_format (bool): Indicates whether inverse text normalization is enabled.
		keyterm (str): Optional transcription-bias term.
		model (str): Grok text model used for translation.
		prompt (str): Translation prompt sent to the Grok model.
		response (Any): Latest provider response.
		transcript (str): Text returned by the Speech-to-Text API.
		translation (str): Text returned by the Grok translation request.
		result (Dict[str, Any]): Parsed Speech-to-Text response.
		params (List[Tuple[str, str]]): Speech-to-Text multipart parameters.
		chat (Any): xAI chat used for translation.
		client (Optional[Client]): xAI SDK client.
		duration (float): Source audio duration returned by Speech-to-Text.
		words (List[Dict[str, Any]]): Word-level transcription segments.
		instructions (str): System instructions for translation.
		response_content (str): Text received from the native chat response.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
		transcriber (Transcription): Speech recognizer for the source recording.
		transcription_response (Any): Original recognition response retained during translation.
	"""
	instructions: str
	response_content: str
	suffix: str
	transcriber: 'Transcription'
	transcription_response: Any
	api_key: str
	base_url: str
	audio_path: str
	file_name: str
	mime_type: str
	source_language: str
	target_language: str
	text_format: bool
	keyterm: str
	model: str
	prompt: str
	response: Any
	transcript: str
	translation: str
	result: Dict[ str, Any ]
	params: List[ tuple[ str, str ] ]
	chat: Any
	client: Optional[ Client ]
	duration: float
	words: List[ Dict[ str, Any ] ]
	
	def __init__( self, model: str = 'grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI audio-translation configuration and runtime state without
			executing a provider request.
		
		Args:
			model (str): Default Grok text model used for translation. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.audio_path = ''
		self.file_name = ''
		self.mime_type = ''
		self.source_language = ''
		self.target_language = 'en'
		self.text_format = False
		self.keyterm = ''
		self.model = model
		self.prompt = ''
		self.instructions = ''
		self.response = None
		self.transcriber = None
		self.transcription_response = None
		self.transcript = ''
		self.translation = ''
		self.result = { }
		self.params = [ ]
		self.chat = None
		self.client = None
		self.duration = 0.0
		self.words = [ ]
		self.response_content = ''
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Get translation-model options.
		
		Purpose:
			Returns Grok text models exposed for transcript translation.
		
		Returns:
			List[str]: Supported Grok text model identifiers.
		"""
		return cfg.GROK_TEXT_MODELS.copy( )
	
	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns language codes supported for xAI Speech-to-Text formatting and transcript
			translation selection.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return [ 'ar', 'cs', 'da', 'de', 'en', 'es', 'fa', 'fil', 'fr', 'hi', 'id', 'it', 'ja',
			'ko', 'mk', 'ms', 'nl', 'pl', 'pt', 'ro', 'ru', 'sv', 'th', 'tr', 'vi', ]
	
	@property
	def mime_options( self ) -> List[ str ]:
		"""Get audio MIME-type options.
		
		Purpose:
			Returns common container MIME types accepted by the xAI Speech-to-Text endpoint.
		
		Returns:
			List[str]: Supported audio MIME-type values.
		"""
		return [ 'audio/mpeg', 'audio/mp3', 'audio/wav', 'audio/x-wav', 'audio/flac', 'audio/ogg',
			'audio/webm', 'audio/mp4', 'audio/aac', 'audio/m4a', ]
	
	@property
	def format_options( self ) -> List[ bool ]:
		"""Get text-formatting options.
		
		Purpose:
			Returns the Boolean values supported by the Speech-to-Text inverse text
			normalization argument.
		
		Returns:
			List[bool]: Available text-formatting values.
		"""
		return [ False, True, ]
	
	def get_mime_type( self, path: str ) -> str:
		"""Get audio MIME type.
		
		Purpose:
			Determines the MIME type of a required local audio file from its extension.
		
		Args:
			path (str): Required local audio-file path.
		
		Returns:
			str: Audio MIME type.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			self.audio_path = path
			self.suffix = Path( self.audio_path ).suffix.lower( )
			self.mime_type = { '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.flac': 'audio/flac',
				'.ogg': 'audio/ogg', '.webm': 'audio/webm', '.m4a': 'audio/mp4',
				'.mp4': 'audio/mp4', '.aac': 'audio/aac', }.get( self.suffix,
				'application/octet-stream', )
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def transcribe( self, path: str, source_language: str = '', text_format: bool = False, mime_type: str = '', keyterm: str = '' ) -> str:
		"""Transcribe source audio.
		
		Purpose:
			Transcribes a required local audio file through the xAI Speech-to-Text endpoint
			using optional language-formatting and keyterm controls.
		
		Args:
			path (str): Required local audio-file path.
			source_language (str): Optional language code used with text formatting. Defaults to ''.
			text_format (bool): Indicates whether inverse text normalization is enabled. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (str): Optional term used to bias transcription. Defaults to ''.
		
		Returns:
			str: Generated source transcript.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			self.audio_path = path
			self.source_language = source_language
			self.text_format = text_format
			self.mime_type = mime_type
			self.keyterm = keyterm
			return self.transcribe_source( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'transcribe( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def transcribe_source( self ) -> str:
		"""Transcribe the selected source before translation.

		Purpose:
			Transcribe the selected source before translation. Use the validated request state shared by the calling operations.

		Returns:
			str: Source-language transcript.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.transcriber = Transcription( )
			self.transcript = self.transcriber.transcribe( self.audio_path, self.source_language,
				self.text_format, self.mime_type, self.keyterm )
			self.source_language = self.transcriber.language
			self.mime_type = self.transcriber.mime_type
			self.file_name = self.transcriber.file_name
			self.transcription_response = self.transcriber.response
			self.response = self.transcription_response
			self.result = self.transcriber.result
			self.duration = self.transcriber.duration
			self.words = self.transcriber.words
			self.params = self.transcriber.params
			return self.transcript
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'transcribe_source( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def get_output_text( self ) -> str:
		"""Get translated text.
		
		Purpose:
			Extracts translated text from the latest Grok chat response.
		
		Returns:
			str: Generated translated text or an empty string.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.translation = ''
			if self.response is None:
				return self.translation
			
			self.response_content = self.response.content
			if self.response_content:
				self.translation = self.response_content
			
			return self.translation
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def translate( self, path: str, target_language: str, model: str, source_language: str = '', text_format: bool = False, mime_type: str = '', keyterm: str = '', instruct: str = '' ) -> str:
		"""Translate spoken audio.
		
		Purpose:
			Transcribes a required local audio file through xAI Speech-to-Text and translates
			the transcript into a required target language through a required Grok text model.
		
		Args:
			path (str): Required local audio-file path.
			target_language (str): Required target language or language code.
			model (str): Required Grok text model identifier.
			source_language (str): Optional source-language formatting code. Defaults to ''.
			text_format (bool): Indicates whether inverse text normalization is enabled. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (str): Optional term used to bias transcription. Defaults to ''.
			instruct (str): Optional translation system instruction. Defaults to ''.
		
		Returns:
			str: Generated translated text.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'target_language', target_language, )
			throw_if( 'model', model )
			self.target_language = target_language
			self.model = model
			self.instructions = instruct
			self.translation = ''
			self.response = None
			self.audio_path = path
			self.source_language = source_language
			self.text_format = text_format
			self.mime_type = mime_type
			self.keyterm = keyterm
			self.transcribe_source( )
			self.prompt = (f'Translate the following transcript into '
			               f'{self.target_language}. Preserve the meaning, '
			               f'tone, names, numbers, technical terms, and '
			               f'speaker distinctions. Return only the translated '
			               f'text.\n\n{self.transcript}')
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( model=self.model, )
			
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			self.translation = self.get_output_text( )
			throw_if( 'translation', self.translation, )
			return self.translation
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'translate( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Translation wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'audio_path', 'file_name', 'mime_type',
			'source_language', 'target_language', 'text_format', 'keyterm', 'model', 'prompt',
			'instructions', 'response', 'transcript', 'translation', 'result', 'params', 'chat',
			'client', 'duration', 'words', 'model_options', 'language_options', 'mime_options',
			'format_options', 'get_mime_type', 'transcribe', 'get_output_text', 'translate', ]

class Transcription( Grok ):
	"""Provide xAI speech-to-text workflow support.
	
	Purpose:
		Provides batch audio transcription through the xAI Speech-to-Text REST API. The class
		assigns accepted arguments to object members, constructs the provider multipart request,
		uploads the required local audio file, and extracts transcript text, duration, detected
		language, word-level timestamps, and channel-level results from the provider response.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		audio_path (str): Local audio-file path used by the current request.
		file_name (str): Source audio filename.
		mime_type (str): Source audio MIME type.
		language (str): Optional source-language hint.
		text_format (bool): Indicates whether inverse text normalization is enabled.
		model (str): Transcription model identifier.
		multichannel (bool): Transcribe channels independently.
		keyterm (Union[str, List[str]]): Optional transcription-bias term.
		response (Any): Latest provider response.
		transcript (str): Transcript extracted from the latest response.
		result (Dict[str, Any]): Parsed Speech-to-Text response.
		words (List[Dict[str, Any]]): Word-level transcription results.
		channels (List[Dict[str, Any]]): Channel-level transcription results.
		duration (float): Audio duration returned by the provider.
		params (List[Tuple[str, str]]): Multipart Speech-to-Text parameters.
		content_type (str): Response media type used to select the decoder.
		filepath (str): Local audio file path.
		output_format (bool): Whether to format recognized text.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
	"""
	content_type: str
	filepath: str
	output_format: bool
	suffix: str
	api_key: str
	base_url: str
	audio_path: str
	file_name: str
	mime_type: str
	language: str
	text_format: bool
	keyterm: Union[ str, List[ str ] ]
	multichannel: bool
	response: Any
	transcript: str
	result: Dict[ str, Any ]
	words: List[ Dict[ str, Any ] ]
	channels: List[ Dict[ str, Any ] ]
	duration: float
	params: List[ tuple[ str, str ] ]
	
	def __init__( self ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI Speech-to-Text configuration and runtime state without executing a
			provider request.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.audio_path = ''
		self.filepath = ''
		self.file_name = ''
		self.mime_type = ''
		self.language = ''
		self.text_format = False
		self.output_format = False
		self.keyterm = ''
		self.model = 'grok-voice-transcribe-2.0'
		self.multichannel = False
		self.response = None
		self.transcript = ''
		self.result = { }
		self.words = [ ]
		self.channels = [ ]
		self.duration = 0.0
		self.params = [ ]
		self.content_type = ''
	
	@property
	def format_options( self ) -> List[ bool ]:
		"""Get text-formatting options.
		
		Purpose:
			Returns the Boolean values accepted by the xAI inverse text-normalization argument.
		
		Returns:
			List[bool]: Available text-formatting values.
		"""
		return [ False, True, ]
	
	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns language codes supported by the xAI Speech-to-Text workflow.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return [ '', 'ar', 'cs', 'da', 'de', 'en', 'es', 'fa', 'fil', 'fr', 'hi', 'id', 'it', 'ja',
			'ko', 'mk', 'ms', 'nl', 'pl', 'pt', 'ro', 'ru', 'sv', 'th', 'tr', 'vi', ]
	
	@property
	def mime_options( self ) -> List[ str ]:
		"""Get audio MIME-type options.
		
		Purpose:
			Returns common audio MIME types accepted by the xAI Speech-to-Text endpoint.
		
		Returns:
			List[str]: Supported audio MIME-type values.
		"""
		return [ 'audio/mpeg', 'audio/mp3', 'audio/wav', 'audio/x-wav', 'audio/flac', 'audio/ogg',
			'audio/webm', 'audio/mp4', 'audio/aac', 'audio/m4a', ]
	
	def get_mime_type( self, path: str ) -> str:
		"""Get audio MIME type.
		
		Purpose:
			Determines the MIME type of a required local audio file from its extension.
		
		Args:
			path (str): Required local audio-file path.
		
		Returns:
			str: Audio MIME type.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			self.audio_path = path
			return self.resolve_audio_type( )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Transcription'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def resolve_audio_type( self ) -> str:
		"""Identify the selected audio type by extension.

		Purpose:
			Identify the selected audio type by extension. Use the validated request state shared by the calling operations.

		Returns:
			str: Supported audio MIME type.

		Raises:
			Error: The provider request or response processing failed.
		"""
		try:
			self.suffix = Path( self.audio_path ).suffix.lower( )
			self.mime_type = { '.mp3': 'audio/mpeg', '.mpeg': 'audio/mpeg', '.wav': 'audio/wav',
				'.flac': 'audio/flac', '.ogg': 'audio/ogg', '.oga': 'audio/ogg',
				'.webm': 'audio/webm', '.m4a': 'audio/mp4', '.mp4': 'audio/mp4',
				'.aac': 'audio/aac', }.get( self.suffix, '', )
			throw_if( 'mime_type', self.mime_type )
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Transcription'
			exception.method = 'resolve_audio_type( self ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def transcribe( self, path: str, language: str = '', format: bool = False, mime_type: str = '', keyterm: Union[ str, List[ str ] ] = '', model: str = 'grok-voice-transcribe-2.0', multichannel: bool=False ) -> str:
		"""Transcribe audio.
		
		Purpose:
			Uploads a required local audio file to the xAI batch Speech-to-Text endpoint and
			returns the generated transcript. Optional language, inverse text normalization,
			MIME type, and keyterm-bias settings are included when supplied.
		
		Args:
			path (str): Required local audio-file path.
			language (str): Optional source-language hint. Defaults to ''.
			format (bool): Indicates whether inverse text normalization is enabled. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (Union[str, List[str]]): Up to 100 terms of 1–50 characters each. Defaults to ''.
			model (str): Batch transcription model identifier. Defaults to 'grok-voice-transcribe-2.0'.
			multichannel (bool): Request separate channel transcripts. Defaults to False.

		Returns:
			str: Generated transcript text.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'path', path )
			if mime_type != '':
				throw_if( 'mime_type', mime_type )
			throw_if( 'stt_options', ( model, format, language, keyterm, multichannel ) )
			self.transcript = ''
			self.result = { }
			self.words = [ ]
			self.channels = [ ]
			self.duration = 0.0
			self.response = None
			self.audio_path = path
			self.filepath = path
			self.language = language
			self.text_format = format
			self.output_format = format
			self.mime_type = mime_type
			self.keyterm = keyterm
			self.model = model
			self.multichannel = multichannel
			self.file_name = Path( self.audio_path ).name
			
			if not self.mime_type:
				self.resolve_audio_type( )

			self.params = [ ( 'model', self.model ), ( 'format', str( self.text_format ).lower( ) ), ( 'multichannel', str( self.multichannel ).lower( ) ) ]

			if self.language:
				self.params.append( ('language', self.language,) )
			
			if self.keyterm:
				self.params.extend( ( 'keyterm', item ) for item in ( [ self.keyterm ] if isinstance( self.keyterm, str ) else self.keyterm ) )
			
			with open( self.audio_path, 'rb' ) as source:
				self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}'
				                                    f'/stt'),
					headers={ 'Authorization': (f'Bearer {self.api_key}'), }, data=self.params,
					files={ 'file': (self.file_name, source, self.mime_type,), },
					timeout=self.timeout, )
			
			self.response.raise_for_status( )
			self.content_type = self.response.headers.get( 'Content-Type', '' )
			
			if 'application/json' in self.content_type.lower( ):
				self.result = self.response.json( )
				self.transcript = self.result.get( 'text', '' ) or ''
				self.language = self.result.get( 'language', self.language ) or self.language
				self.duration = self.result.get( 'duration', 0.0 ) or 0.0
				self.words = self.result.get( 'words', [ ], ) or [ ]
				self.channels = self.result.get( 'channels', [ ], ) or [ ]
			else:
				self.transcript = self.response.text
				self.result = { 'text': self.transcript, 'language': self.language,
					'duration': self.duration, 'words': self.words, 'channels': self.channels, }
			
			throw_if( 'transcript', self.transcript )
			return self.transcript
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Transcription'
			exception.method = 'transcribe( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def get_result( self ) -> Dict[ str, Any ]:
		"""Get transcription result.
		
		Purpose:
			Returns the complete parsed response from the latest xAI Speech-to-Text request.
		
		Returns:
			Dict[str, Any]: Parsed transcription response.
		"""
		return self.result

	def get_words( self ) -> List[ Dict[ str, Any ] ]:
		"""Get word-level results.
		
		Purpose:
			Returns word-level transcription timestamps from the latest xAI response.
		
		Returns:
			List[Dict[str, Any]]: Word-level transcription results.
		"""
		return self.words

	def get_channels( self ) -> List[ Dict[ str, Any ] ]:
		"""Get channel-level results.
		
		Purpose:
			Returns channel-level transcription results from the latest xAI response.
		
		Returns:
			List[Dict[str, Any]]: Channel-level transcription results.
		"""
		return self.channels

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Transcription wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'audio_path', 'filepath', 'file_name',
			'mime_type', 'language', 'text_format', 'output_format', 'keyterm', 'response',
			'transcript', 'result', 'words', 'channels', 'duration', 'params', 'content_type',
			'format_options', 'language_options', 'mime_options', 'get_mime_type', 'transcribe',
			'get_result', 'get_words', 'get_channels', ]

class Collections( Grok ):
	"""Provide xAI Collections workflow support.
	
	Purpose:
		Provides xAI collection creation, listing, retrieval, updating, deletion, document
		management, and semantic search. The class uses the xAI Management API key for
		collection and indexed-document administration and the standard xAI API key for
		semantic collection searches.
	
	Attributes:
		client (Optional[Client]): xAI SDK client used for collection searches.
		api_key (str): Standard xAI API key.
		management_key (str): xAI Management API key.
		base_url (str): Standard xAI REST API base URL.
		management_base_url (str): xAI Management API base URL.
		model (str): Grok model retained by search workflows.
		prompt (str): Semantic-search query.
		name (str): Collection name used by the current operation.
		description (str): Collection description used by the current operation.
		file_path (str): Local document path used by an upload operation.
		file_name (str): Document filename used by the current operation.
		file_id (str): xAI file identifier used by the current operation.
		file_ids (List[str]): File identifiers used by a batch operation.
		store_id (str): Application-facing collection identifier.
		store_ids (List[str]): Application-facing collection identifiers.
		collection_id (str): Provider collection identifier.
		collection_ids (List[str]): Provider collection identifiers.
		request (Dict[str, Any]): Latest request data.
		response (Any): Latest provider response.
		result (Any): Normalized result from the latest operation.
		params (Dict[str, Any]): Query-string parameters.
		payload (Dict[str, Any]): JSON request body.
		headers (Dict[str, str]): HTTP request headers.
		team_id (str): Optional xAI team identifier.
		limit (int): Maximum number of resources requested.
		order (str): Result ordering.
		sort_by (str): Result sort field.
		pagination_token (str): Pagination token.
		next_token (str): Pagination token returned by the provider.
		filter (str): Provider filter expression.
		collections (Dict[str, str]): Configured collection labels and identifiers.
		documents (Dict[str, str]): Configured document labels and identifiers.
		chat (Any): Native chat session for the active request.
		collection_data (List[Dict[str, Any]]): Unmodified collection records on the current page.
		content (str): Text retained for the collection workflow.
		fields (Dict[str, Any]): Document metadata submitted for indexing.
		method (str): HTTP verb for the management request.
		number (int): Default number of requested outputs.
		output_text (str): Generated answer grounded in collection documents.
		resource_path (str): Resource path relative to the management endpoint.
		response_format (str): Requested output representation.
		results (List[Dict[str, Any]]): Normalized records from the latest page.
		timeout (float): Request deadline in seconds.
		tool_settings (Dict[str, Any]): Arguments for the collection search tool.
	"""
	collection_data: List[ Dict[ str, Any ] ]
	content: str
	fields: Dict[ str, Any ]
	method: str
	number: int
	resource_path: str
	response_format: str
	results: List[ Dict[ str, Any ] ]
	client: Optional[ Client ]
	api_key: str
	management_key: str
	base_url: str
	management_base_url: str
	model: str
	prompt: str
	name: str
	description: str
	file_path: str
	file_name: str
	file_id: str
	file_ids: List[ str ]
	store_id: str
	store_ids: List[ str ]
	collection_id: str
	collection_ids: List[ str ]
	request: Dict[ str, Any ]
	tool_settings: Dict[ str, Any ]
	chat: Any
	output_text: str
	response: Any
	result: Any
	params: Dict[ str, Any ]
	payload: Dict[ str, Any ]
	headers: Dict[ str, str ]
	team_id: str
	limit: int
	order: str
	sort_by: str
	pagination_token: str
	next_token: str
	filter: str
	collections: Dict[ str, str ]
	documents: Dict[ str, str ]
	
	def __init__( self, model: str = 'grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI collection-management and semantic-search state without executing a
			provider request.
		
		Args:
			model (str): Default Grok model retained by collection-search workflows. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.management_key = cfg.XAI_MANAGEMENT_KEY
		self.management_base_url = cfg.XAI_MANAGEMENT_BASE_URL
		self.timeout = 3600
		self.client = None
		self.model = model
		self.prompt = ''
		self.response_format = ''
		self.number = 1
		self.content = ''
		self.name = ''
		self.description = ''
		self.file_path = ''
		self.file_name = ''
		self.file_id = ''
		self.file_ids = [ ]
		self.store_id = ''
		self.store_ids = [ ]
		self.collection_id = ''
		self.collection_ids = [ ]
		self.request = { }
		self.tool_settings = { }
		self.chat = None
		self.output_text = ''
		self.response = None
		self.result = None
		self.params = { }
		self.payload = { }
		self.headers = { }
		self.team_id = ''
		self.limit = 100
		self.order = 'desc'
		self.sort_by = 'collection_name'
		self.pagination_token = ''
		self.next_token = ''
		self.filter = ''
		self.collections = cfg.GROK_COLLECTIONS.copy( )
		self.documents = cfg.GROK_DOCUMENTS.copy( )
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Get model options.
		
		Purpose:
			Returns Grok models exposed for collection-grounded generation workflows.
		
		Returns:
			List[str]: Supported Grok model identifiers.
		"""
		return cfg.GROK_TEXT_MODELS.copy( )
	
	@property
	def order_options( self ) -> List[ str ]:
		"""Get ordering options.
		
		Purpose:
			Returns ordering values supported by xAI collection and document list operations.
		
		Returns:
			List[str]: Supported ordering values.
		"""
		return [ 'asc', 'desc', ]
	
	@property
	def collection_sort_options( self ) -> List[ str ]:
		"""Get collection sort options.
		
		Purpose:
			Returns fields supported for sorting collection-list results.
		
		Returns:
			List[str]: Supported collection sort fields.
		"""
		return [ 'collection_name', 'created_at', 'documents_count', ]
	
	@property
	def document_sort_options( self ) -> List[ str ]:
		"""Get document sort options.
		
		Purpose:
			Returns fields supported for sorting collection-document results.
		
		Returns:
			List[str]: Supported document sort fields.
		"""
		return [ 'name', 'created_at', 'size_bytes', 'status', ]
	
	def get_collection_id( self, store_id: str ) -> str:
		"""Get provider collection identifier.
		
		Purpose:
			Resolves a required application-facing store identifier or configured collection
			label to the corresponding xAI collection identifier.
		
		Args:
			store_id (str): Required store identifier or configured collection label.
		
		Returns:
			str: Provider collection identifier.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'store_id', store_id )
			self.store_id = store_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			return self.collection_id
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_collection_id( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def get_collection_name( self, collection_id: str ) -> str:
		"""Get configured collection name.
		
		Purpose:
			Resolves a required provider collection identifier to its configured
			application-facing label when one is available.
		
		Args:
			collection_id (str): Required provider collection identifier.
		
		Returns:
			str: Configured collection label or the original identifier.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'collection_id', collection_id, )
			self.collection_id = collection_id
			
			for label, identifier in self.collections.items( ):
				if identifier == self.collection_id:
					return label
			
			return self.collection_id
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_collection_name( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def build_management_headers( self ) -> Dict[ str, str ]:
		"""Build Management API headers.
		
		Purpose:
			Builds authenticated JSON headers for xAI collection-management requests.
		
		Returns:
			Dict[str, str]: Management API request headers.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			self.headers = { 'Authorization': (f'Bearer {self.management_key}'),
				'Content-Type': 'application/json', }
			return self.headers
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'build_management_headers( self ) -> Dict[ str, str ]:'
			Logger( ).write( exception )
			raise exception
	
	def execute_management_request( self, method: str, path: str, params: Optional[ Dict[ str, Any ] ]=None, payload: Optional[ Dict[ str, Any ] ]=None ) -> Any:
		"""Execute Management API request.
		
		Purpose:
			Executes an authenticated xAI collection-management request and returns its decoded
			JSON body when present.
		
		Args:
			method (str): Required HTTP method.
			path (str): Required Management API resource path.
			params (Optional[Dict[str, Any]]): Optional query-string parameters. Defaults to None.
			payload (Optional[Dict[str, Any]]): Optional JSON request body. Defaults to None.
		
		Returns:
			Any: Decoded JSON response or an empty dictionary.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if params is not None and params != { }:
				throw_if( 'params', params )
			if payload is not None and payload != { }:
				throw_if( 'payload', payload )
			throw_if( 'method', method )
			throw_if( 'path', path )
			self.method = method
			self.resource_path = path
			self.params = params if params is not None else { }
			self.payload = payload if payload is not None else { }
			self.headers = self.build_management_headers( )
			self.response = requests.request( method=self.method,
				url=(f'{self.management_base_url.rstrip( "/" )}/'
				     f'{self.resource_path.lstrip( "/" )}'), headers=self.headers,
				params=self.params if self.params else None,
				json=self.payload if self.payload else None, timeout=self.timeout, )
			self.response.raise_for_status( )
			
			if not self.response.content:
				self.result = { }
				return self.result
			
			self.result = self.response.json( )
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'execute_management_request( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def normalize_collection( self, collection: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Normalize collection metadata.
		
		Purpose:
			Converts required xAI collection metadata into a stable application-facing record.
		
		Args:
			collection (Dict[str, Any]): Required provider collection metadata.
		
		Returns:
			Dict[str, Any]: Application-facing collection metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'collection', collection )
			collection_id = collection.get( 'collection_id', collection.get( 'id', '' ) )
			name = collection.get( 'collection_name', collection.get( 'name', '' ) )
			
			return { 'id': collection_id, 'collection_id': collection_id,
				'name': name, 'collection_name': name,
				'description': collection.get( 'collection_description',
					collection.get( 'description', '', ), ),
				'created_at': collection.get( 'created_at', None, ),
				'documents_count': collection.get( 'documents_count', 0, ),
				'collection_type': collection.get( 'collection_type', '', ),
				'index_configuration': collection.get( 'index_configuration', { }, ),
				'chunk_configuration': collection.get( 'chunk_configuration', { }, ),
				'field_definitions': collection.get( 'field_definitions', [ ], ),
				'metadata': collection, }
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'normalize_collection( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def normalize_collection_list( self, payload: Dict[ str, Any ] ) -> List[ Dict[ str, Any ] ]:
		"""Normalize collection list.
		
		Purpose:
			Converts a required xAI collection-list response into application-facing records
			and updates the configured name-to-identifier mapping.
		
		Args:
			payload (Dict[str, Any]): Required provider collection-list response.
		
		Returns:
			List[Dict[str, Any]]: Application-facing collection metadata records.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'payload', payload )
			self.payload = payload
			self.next_token = self.payload.get( 'pagination_token' ) or ''
			self.collection_data = self.payload.get( 'collections', [ ], ) or [ ]
			self.results = [ self.normalize_collection( item ) for item in self.collection_data ]
			
			for item in self.results:
				if item[ 'name' ] and item[ 'id' ]:
					label = item[ 'name' ]
					if label in self.collections and self.collections[ label ] != item[ 'id' ]:
						label = f'{label} ({item["id"]})'
					self.collections[ label ] = item[ 'id' ]
			
			return self.results
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'normalize_collection_list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def get_text_output( self, response: Any ) -> Any:
		"""Get collection-search output.
		
		Purpose:
			Extracts textual content or semantic-search matches from a required xAI collection
			search response.
		
		Args:
			response (Any): Required xAI collection-search response.
		
		Returns:
			Any: Search text, semantic matches, according to the selected response format.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'response', response )
			self.response = response
			self.output_text = self.response.content
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_text_output( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def create( self, name: str, description: str='' ) -> Dict[ str, Any ]:
		"""Create a collection.
		
		Purpose:
			Creates an xAI collection with a required name and optional description.
		
		Args:
			name (str): Required collection name.
			description (str): Optional collection description. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Created collection metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'name', name )
			self.name = name
			self.description = description
			self.payload = { 'collection_name': self.name, }
			
			if self.description:
				self.payload[ 'collection_description' ] = self.description
			
			self.result = self.execute_management_request( 'POST', '/collections',
				payload=self.payload, )
			self.result = self.normalize_collection( self.result )
			self.collection_id = self.result[ 'id' ]
			
			if self.name and self.collection_id:
				self.collections[ self.name ] = self.collection_id
			
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def list( self, limit: int=100, order: str='desc', sort_by: str='collection_name', pagination_token: str='', filter: str='', team_id: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List collections.
		
		Purpose:
			Lists xAI collections using pagination, ordering, sorting, filtering, and optional
			team scope.
		
		Args:
			limit (int): Maximum number of collections requested. Defaults to 100.
			order (str): Result ordering. Defaults to 'desc'.
			sort_by (str): Collection sort field. Defaults to 'collection_name'.
			pagination_token (str): Optional pagination token. Defaults to ''.
			filter (str): Optional provider filter expression. Defaults to ''.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing collection metadata records.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'limit', limit )
			if pagination_token != '':
				throw_if( 'pagination_token', pagination_token )
			throw_if( 'order', ( order, self.order_options ) )
			throw_if( 'sort_by', ( sort_by, self.collection_sort_options ) )
			if team_id != '':
				throw_if( 'team_id', team_id )
			self.limit = limit
			self.order = order
			self.sort_by = sort_by
			self.pagination_token = pagination_token
			self.filter = filter
			self.team_id = team_id
			self.params = { 'limit': self.limit, 'order': self.order, 'sort_by': self.sort_by, }
			
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			if self.filter:
				self.params[ 'filter' ] = self.filter
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET', '/collections',
				params=self.params, )
			return self.normalize_collection_list( self.result )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def retrieve( self, store_id: str, team_id: str='' ) -> Dict[ str, Any ]:
		"""Retrieve a collection.
		
		Purpose:
			Retrieves metadata for a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Application-facing collection metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			self.store_id = store_id
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				f'/collections/{self.collection_id}', params=self.params, )
			return self.normalize_collection( self.result )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def update( self, store_id: str, name: str='', description: str='' ) -> Dict[ str, Any ]:
		"""Update a collection.
		
		Purpose:
			Updates the name or description of a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			name (str): Optional replacement collection name. Defaults to ''.
			description (str): Optional replacement collection description. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Updated collection metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'store_id', store_id )
			self.store_id = store_id
			self.name = name
			self.description = description
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.payload = { }
			
			if self.name:
				self.payload[ 'collection_name' ] = self.name
			
			if self.description:
				self.payload[ 'collection_description' ] = self.description
			
			throw_if( 'payload', self.payload )
			self.result = self.execute_management_request( 'PUT',
				f'/collections/{self.collection_id}', payload=self.payload, )
			self.result = self.normalize_collection( self.result )
			
			if self.name:
				self.collections[ self.name ] = self.collection_id
			
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'update( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def delete( self, store_id: str, team_id: str='' ) -> bool:
		"""Delete a collection.
		
		Purpose:
			Deletes a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			bool: True when the deletion request completes.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			self.store_id = store_id
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.execute_management_request( 'DELETE', f'/collections/{self.collection_id}',
				params=self.params, )
			
			for label, identifier in list( self.collections.items( ) ):
				if identifier == self.collection_id:
					del self.collections[ label ]
			
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'delete( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception
	
	def add_document( self, store_id: str, file_id: str, fields: Optional[ Dict[ str, Any ] ]=None ) -> Any:
		"""Add a document to a collection.
		
		Purpose:
			Adds a required existing xAI file to a required collection and optionally assigns
			document metadata fields.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			fields (Optional[Dict[str, Any]]): Optional collection document fields. Defaults to None.
		
		Returns:
			Any: Provider document-addition result.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if fields is not None and fields != { }:
				throw_if( 'fields', fields )
			throw_if( 'store_id', store_id )
			throw_if( 'file_id', file_id )
			self.store_id = store_id
			self.file_id = file_id
			self.fields = fields if fields is not None else { }
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.payload = { }
			
			if self.fields:
				self.payload[ 'fields' ] = self.fields
			
			self.result = self.execute_management_request( 'POST',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), payload=self.payload, )
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'add_document( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def list_documents( self, store_id: str, limit: int = 100, order: str = 'desc', sort_by: str = 'name', pagination_token: str = '', filter: str = '', team_id: str = '' )  ->  List[ Dict[ str, Any ] ]:
		"""List collection documents.
		
		Purpose:
			Lists documents in a required xAI collection using pagination, ordering, sorting,
			filtering, and optional team scope.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			limit (int): Maximum number of documents requested. Defaults to 100.
			order (str): Result ordering. Defaults to 'desc'.
			sort_by (str): Document sort field. Defaults to 'name'.
			pagination_token (str): Optional pagination token. Defaults to ''.
			filter (str): Optional document filter expression. Defaults to ''.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Collection document metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'limit', limit )
			if pagination_token != '':
				throw_if( 'pagination_token', pagination_token )
			throw_if( 'order', ( order, self.order_options ) )
			throw_if( 'sort_by', ( sort_by, self.document_sort_options ) )
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			self.store_id = store_id
			self.limit = limit
			self.order = order
			self.sort_by = sort_by
			self.pagination_token = pagination_token
			self.filter = filter
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { 'limit': self.limit, 'order': self.order, 'sort_by': self.sort_by, }
			
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			if self.filter:
				self.params[ 'filter' ] = self.filter
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents'), params=self.params, )
			self.next_token = self.result.get( 'pagination_token' ) or ''
			return self.result.get( 'documents', [ ], ) or [ ]
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'list_documents( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def retrieve_document( self, store_id: str, file_id: str, team_id: str='' ) -> Dict[ str, Any ]:
		"""Retrieve collection document.
		
		Purpose:
			Retrieves metadata for a required document in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Collection document metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			throw_if( 'file_id', file_id )
			self.store_id = store_id
			self.file_id = file_id
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), params=self.params, )
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve_document( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception
	
	def regenerate_document( self, store_id: str, file_id: str, team_id: str='' ) -> Any:
		"""Regenerate document index.
		
		Purpose:
			Regenerates semantic indices for a required document in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Any: Provider regeneration result.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			throw_if( 'file_id', file_id )
			self.store_id = store_id
			self.file_id = file_id
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'PATCH',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), params=self.params, )
			return self.result
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'regenerate_document( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception
	
	def remove_document( self, store_id: str, file_id: str, team_id: str='' ) -> bool:
		"""Remove a collection document.
		
		Purpose:
			Removes a required document from a required xAI collection without deleting the
			underlying xAI file.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			bool: True when the removal request completes.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			throw_if( 'file_id', file_id )
			self.store_id = store_id
			self.file_id = file_id
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.execute_management_request( 'DELETE', (f'/collections/{self.collection_id}/'
			                                            f'documents/{self.file_id}'),
				params=self.params, )
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'remove_document( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception
	
	def batch_get_documents( self, store_id: str, file_ids: List[ str ], team_id: str='' ) -> List[ Dict[ str, Any ] ]:
		"""Retrieve document metadata in a batch.
		
		Purpose:
			Retrieves metadata for required file identifiers in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_ids (List[str]): Required xAI file identifiers.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Requested collection document metadata.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			if team_id != '':
				throw_if( 'team_id', team_id )
			throw_if( 'store_id', store_id )
			throw_if( 'file_ids', file_ids )
			self.store_id = store_id
			self.file_ids = file_ids
			self.team_id = team_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.params = { 'file_ids': self.file_ids, }
			
			if self.team_id:
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents:batchGet'), params=self.params, )
			return self.result.get( 'documents', [ ], ) or [ ]
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'batch_get_documents( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception
	
	def retrieve_matches( self, prompt: str, store_id: str, filter: str = '' ) -> Any:
		"""Retrieve matching collection documents.

		Purpose:
			Executes direct collection retrieval independently of text generation.

		Args:
			prompt (str): Required semantic-search query.
			store_id (str): Required collection identifier or configured label.
			filter (str): Must be empty because the pinned SDK has no metadata filter. Defaults to ''.

		Returns:
			Any: Native collection-search response.

		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'store_id', store_id )
			if filter != '':
				throw_if( 'grounded_filter', filter )
			self.prompt = prompt
			self.store_id = store_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.collection_ids = [ self.collection_id ]
			self.filter = filter
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.request = { 'query': self.prompt, 'collection_ids': self.collection_ids }
			self.response = self.client.collections.search( **self.request )
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve_matches( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def search( self, prompt: str, store_id: str, model: str, filter: str = '' ) -> str:
		"""Search a collection.
		
		Purpose:
			Generates a grounded answer from the selected xAI collection and model.
		
		Args:
			prompt (str): Required semantic-search query.
			store_id (str): Required collection identifier or configured label.
			model (str): Required Grok model used for generation.
			filter (str): Compatibility argument; nonempty filters are unsupported for grounded generation. Defaults to ''.
		
		Returns:
			str: Generated grounded response.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'store_id', store_id )
			throw_if( 'model', model )
			if filter != '':
				throw_if( 'grounded_filter', filter )
			self.prompt = prompt
			self.store_id = store_id
			self.model = model
			self.filter = filter
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			self.collection_ids = [ self.collection_id, ]
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.tool_settings = { 'collection_ids': self.collection_ids }
			self.chat = self.client.chat.create( model=self.model, tools=[ collections_search( **self.tool_settings ) ] )
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			return self.get_text_output( self.response )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'search( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def survey( self, prompt: str, store_ids: List[ str ], model: str, filter: str = '' ) -> str:
		"""Search multiple collections.
		
		Purpose:
			Generates a grounded answer for a required query across multiple required xAI
			collections.
		
		Args:
			prompt (str): Required semantic-search query.
			store_ids (List[str]): Required collection identifiers or configured labels.
			model (str): Required Grok model used for generation.
			filter (str): Compatibility argument; nonempty filters are unsupported for grounded generation. Defaults to ''.
		
		Returns:
			str: Generated grounded response.
		
		Raises:
			Error: Re-raised after the exception is logged.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'store_ids', store_ids )
			throw_if( 'model', model )
			if filter != '':
				throw_if( 'grounded_filter', filter )
			self.prompt = prompt
			self.store_ids = store_ids
			self.model = model
			self.filter = filter
			self.collection_ids = [ self.collections.get( item, item ) for item in self.store_ids ]
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.tool_settings = { 'collection_ids': self.collection_ids }
			self.chat = self.client.chat.create( model=self.model, tools=[ collections_search( **self.tool_settings ) ] )
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			return self.get_text_output( self.response )
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'survey( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception
	
	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Collections wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'management_key', 'base_url', 'management_base_url', 'timeout',
			'client', 'model', 'prompt', 'response_format', 'number', 'content', 'name',
			'description', 'file_path', 'file_name', 'file_id', 'file_ids', 'store_id',
			'store_ids',
			'collection_id', 'collection_ids', 'request', 'response', 'result', 'params',
			'payload',
			'headers', 'team_id', 'limit', 'order', 'sort_by', 'pagination_token', 'next_token',
			'filter', 'collections', 'documents', 'model_options', 'order_options',
			'collection_sort_options', 'document_sort_options', 'get_collection_id',
			'get_collection_name', 'build_management_headers', 'execute_management_request',
			'normalize_collection', 'normalize_collection_list', 'get_text_output', 'create',
			'list', 'retrieve', 'update', 'delete', 'add_document', 'list_documents',
			'retrieve_document', 'regenerate_document', 'remove_document', 'batch_get_documents',
			'retrieve_matches', 'search', 'survey', ]
