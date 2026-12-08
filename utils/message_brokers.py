import boto3
import json
import sys
import pika
import time
from urllib.parse import quote
from confluent_kafka import Producer, Consumer


# Parent class with the methods each child class should implement
class MessageBroker:
    """ A base class representing a message broker.

    This class defines the common interface for interacting with message brokers,
    such as receiving messages, sending messages, and closing the connection.

    Methods:
    --------
    receive_messages: Receives messages from the message broker.
    send_messages(self): Sends a message through the message broker.
    close(self): Closes the connection to the message broker.
    """

    def __init__(self) -> None:
        """ Initializes the MessageBroker object.

        """
        pass

    def receive_message(self):
        """ Receives message from the message broker.

        """
        raise NotImplementedError(
            "receive_message method must be implemented in child class")

    def send_messages(self):
        """ Sends a message through the message broker.

        """
        raise NotImplementedError(
            "send_message method must be implemented in child class")

    def close(self):
        """ Closes the connection to the message broker.

        """
        raise NotImplementedError(
            "close method must be implemented in child class")


# Child classes with the implementation specific to each message broker
# RabbitMQ
class RabbitMQ(MessageBroker):
    """ A class representing a message broker using RabbitMQ.

    This class inherits from the MessageBroker base class and provides
    implementation specific to RabbitMQ.

    """

    def __init__(self, queue_name: str = '', target_queue_name: str = '', exchange: str = '', host: str = '', username: str = '', password: str = ''):
        """ Initializes the RabbitMQ object.

        Parameters:
        -----------
        queue_name : str
            The name of the RabbitMQ queue. Defaults to an empty string.
        exchange : str
            The name of the RabbitMQ exchange. Defaults to an empty string.
        host : str
            The hostname of the RabbitMQ server. Defaults to an empty string.
        username : str
            The username to authenticate with RabbitMQ. Defaults to an empty string.
        password : str
            The password to authenticate with RabbitMQ. Defaults to an empty string.

        """

        self.queue_name = queue_name
        self.exchange = exchange
        self.host = host
        self.username = username
        self.password = password
        self.target_queue_name = target_queue_name
        self.connection = None
        self.readChannel = None
        self.publishChannel = None
        # The message being processed: (channel it arrived on, delivery tag).
        # It stays unacknowledged until ack_message() or requeue_message().
        self.pending_delivery = None

        # Establish connection to RabbitMQ
        self.connect()

        # Declare quorum queue
        try:
            self.readChannel.queue_declare(
                queue=self.queue_name,
                durable=True,
                arguments={'x-queue-type': 'quorum'})
        except AttributeError:
            raise Exception(
                "Connection to RabbitMQ is not opened, have you filled in the correct credentials?")

        # Check if connection is open otherwise kill
        if self.connection is None or not self.connection.is_open:
            print("Connection to RabbitMQ is not open")
            sys.exit(1)

    def connect(self) -> None:
        """ Establishes a connection to RabbitMQ.

        """

        if self.connection is not None and self.connection.is_open:
            try:
                self.connection.close()
            except pika.exceptions.AMQPError:
                pass

        host = self.host
        username = self.username
        password = self.password

        # Check if required credentials are provided
        if host and username and password:
            protocol = ''
            if host.find('amqp://') != -1:
                protocol = 'amqp'
                host = host.replace('amqp://', '')
            if host.find('amqps://') != -1:
                protocol = 'amqps'
                host = host.replace('amqps://', '')

            encoded_username = quote(username, safe='')
            encoded_password = quote(password, safe='')
            if not protocol:
                url_string = "amqp://" + encoded_username + ":" + encoded_password + \
                    "@" + host + "/"
            else:
                url_string = protocol + "://" + encoded_username + ":" + encoded_password + \
                    "@" + host + "/"

            url_parameter = pika.URLParameters(url_string)
            url_parameter.heartbeat = 120
            url_parameter.blocked_connection_timeout = 300
            self.connection = pika.BlockingConnection(url_parameter)
            self.readChannel = self.connection.channel()
            self.publishChannel = self.connection.channel()

    def ensure_connection(self) -> None:
        """Ensure the RabbitMQ connection and channels are open."""

        if self.connection is None or self.connection.is_closed:
            print("Connection to RabbitMQ is not open, reconnecting")
            self.connect()

        if self.readChannel is None or self.readChannel.is_closed:
            print("Read channel to RabbitMQ is closed, recreating")
            self.readChannel = self.connection.channel()

        if self.publishChannel is None or self.publishChannel.is_closed:
            print("Publish channel to RabbitMQ is closed, recreating")
            self.publishChannel = self.connection.channel()

    def process_data_events(self) -> None:
        """Service BlockingConnection events so heartbeats are sent."""

        try:
            self.ensure_connection()
            self.connection.process_data_events(time_limit=0)
        except (pika.exceptions.AMQPHeartbeatTimeout,
                pika.exceptions.AMQPConnectionError,
                pika.exceptions.ConnectionClosed,
                pika.exceptions.ConnectionClosedByBroker):
            print("Connection lost while servicing RabbitMQ events")
            self.connect()

    def receive_message(self) -> list[dict]:
        """ Receives messages from the RabbitMQ queue.

        """

        if self.pending_delivery is not None:
            print("Previous message was not settled; returning it to the queue")
            self.requeue_message()

        try:
            self.ensure_connection()
            self.connection.process_data_events(time_limit=0)

            # Fetch a message from the queue. It is acknowledged only after it
            # was processed (ack_message), so a worker failure or crash puts
            # it back in the queue instead of losing it.
            method_frame, header_frame, body = self.readChannel.basic_get(
                self.queue_name, auto_ack=False)

        except (pika.exceptions.AMQPHeartbeatTimeout,
                pika.exceptions.AMQPConnectionError,
                pika.exceptions.ConnectionClosed,
                pika.exceptions.ConnectionClosedByBroker):
            print("Connection lost, reconnecting to RabbitMQ")
            self.connect()
            method_frame, header_frame, body = self.readChannel.basic_get(
                self.queue_name, auto_ack=False)

        # If no message available, sleep and return empty list
        if body is None:
            self.connection.process_data_events(time_limit=0)
            time.sleep(3.0)
            self.process_data_events()
            return []

        self.pending_delivery = (self.readChannel, method_frame.delivery_tag)
        try:
            return json.loads(body)
        except ValueError as exc:
            # Unreadable on every delivery: drop it rather than requeue it.
            print(f"Dropping a message that is not valid JSON: {exc}")
            self.ack_message()
            return []

    def ack_message(self) -> None:
        """ Acknowledges the message from the last receive_message().

        Call this once the message was handled, successfully or with a
        permanent failure that a retry would not fix.

        """
        self._settle(requeue=False)

    def requeue_message(self) -> None:
        """ Returns the message from the last receive_message() to the queue.

        Call this when processing failed for a reason that may pass, such as
        Triton or Kerberos Vault being unreachable. The queue is a quorum
        queue, so RabbitMQ counts redeliveries and drops a message after its
        delivery limit (20 by default since RabbitMQ 4.0).

        """
        self._settle(requeue=True)

    def _settle(self, requeue: bool) -> None:
        pending, self.pending_delivery = self.pending_delivery, None
        if pending is None:
            return
        channel, delivery_tag = pending
        if (channel is not self.readChannel or channel.is_closed
                or self.connection is None or not self.connection.is_open):
            # A delivery tag is only valid on its own channel, and using it on
            # another one closes that channel. RabbitMQ already returned the
            # message to the queue when the old channel closed.
            print("Channel changed since the message was received; RabbitMQ requeued it already")
            return
        try:
            if requeue:
                channel.basic_nack(delivery_tag=delivery_tag, requeue=True)
            else:
                channel.basic_ack(delivery_tag=delivery_tag)
            self.connection.process_data_events(time_limit=0)
        except (pika.exceptions.AMQPError,
                pika.exceptions.ChannelClosed,
                pika.exceptions.ConnectionClosed) as exc:
            # The channel is gone, so RabbitMQ requeues the message itself.
            print(f"Could not {'requeue' if requeue else 'acknowledge'} the message ({exc}); "
                  "RabbitMQ requeues it when the channel closes")

    def send_message(self, message: str):
        """ Sends a message to the RabbitMQ queue.

        Parameters:
        -----------
        message : str
            The message to send.

        """

        try:
            self.ensure_connection()
            self.connection.process_data_events(time_limit=0)
            # Publish the message to the RabbitMQ exchange
            self.publishChannel.basic_publish(
                exchange=self.exchange, routing_key=self.target_queue_name, body=message)
            self.connection.process_data_events(time_limit=0)

        # Handle connection and channel closure exceptions
        except (pika.exceptions.ConnectionClosed,
                pika.exceptions.AMQPHeartbeatTimeout,
                pika.exceptions.AMQPConnectionError):
            print('Reconnecting to queue')
            self.connect()
            self.publishChannel.basic_publish(
                exchange=self.exchange, routing_key=self.target_queue_name, body=message)
            self.connection.process_data_events(time_limit=0)
        except pika.exceptions.ChannelClosed:
            print('Reconnecting to queue')
            self.publishChannel = self.connection.channel()
            self.publishChannel.basic_publish(
                exchange=self.exchange, routing_key=self.target_queue_name, body=message)
            self.connection.process_data_events(time_limit=0)

    def close(self) -> bool:
        """ Closes the connection to RabbitMQ.

        """

        self.connection.close()
        return True


# SQS, TO BE TESTED
class SQS(MessageBroker):
    """ A class representing a message broker using Amazon Simple Queue Service (SQS).

    This class inherits from the MessageBroker base class and provides
    implementation specific to SQS.

    """

    def __init__(self, queue_name: str = '', aws_access_key_id: str = '', aws_secret_access_key: str = ''):
        """ Initializes the SQS object.

        Parameters:
        -----------
        queue_name : str
            The name of the SQS queue. Defaults to an empty string.
        aws_access_key_id : str
            The AWS access key ID. Defaults to an empty string.
        aws_secret_access_key : str
            The AWS secret access key. Defaults to an empty string.

        """

        # Set the queue_name attribute
        self.queue_name = queue_name

        # Initialize SQS resource with the specified AWS credentials and region
        self.sqs = boto3.resource('sqs', use_ssl=True,
                                  region_name='eu-west-1',
                                  aws_access_key_id=aws_access_key_id,
                                  aws_secret_access_key=aws_secret_access_key
                                  )

        # Get the SQS queue object by its name
        self.queue = self.sqs.get_queue_by_name(queue_name=self.queue_name)

    def receive_message(self) -> list[dict]:
        """ Receives message from the SQS queue.

        """

        # List to store received messages
        messages = []

        # Iterate over messages received from the queue
        for message in self.queue.receive_messages(MessageAttributeNames=['Author'],
                                                   MaxNumberOfMessages=3,
                                                   WaitTimeSeconds=20,
                                                   VisibilityTimeout=10):
            # Delete the message from the FIFO queue, so other consumers can start processing
            response = message.delete()

            # If message deletion is successful, append the message to the list
            if response['ResponseMetadata']['HTTPStatusCode'] == 200:
                messages.append(json.loads(message.body))

        # Return the list of received messages
        return messages

    def send_message(self, message: str):
        """ Sends a message to the SQS queue.

        Parameters:
        -----------
        message : str
            The message to send to the queue.

        """

        # Send the message to the SQS queue
        self.queue.send_message(MessageBody=message)

    def close(self) -> bool:
        """ Closes the connection to the SQS queue.

        """

        # Since SQS doesn't require explicit connection management,
        # we just return True to indicate successful closure
        return True


# Kafka, TO BE TESTED
class Kafka(MessageBroker):
    """ A class representing a message broker using Apache Kafka.

    This class inherits from the MessageBroker base class and provides
    implementation specific to Apache Kafka.

    """

    def __init__(self, queue_name: str = '', broker: str = '', group_id: str = '', mechanism: str = '', security: str = '', username: str = '', password: str = ''):
        """ Initializes the Kafka object.

        Parameters:
        -----------
        queue_name : str
            The name of the Kafka topic. Defaults to an empty string.
        broker : str, optional
            The hostname and port of the Kafka broker. Defaults to an empty string.
        group_id : str
            The Kafka consumer group ID. Defaults to an empty string.
        mechanism : str
            The Kafka SASL mechanism. Defaults to an empty string.
        security : str
            The Kafka security protocol. Defaults to an empty string.
        username : str
            The username to authenticate with Kafka. Defaults to an empty string.
        password : str
            The password to authenticate with Kafka. Defaults to an empty string.

        """

        # Set the queue_name attribute
        self.queue_name = queue_name

        # Kafka consumer settings
        kafkaC_settings = {
            'bootstrap.servers': broker,
            "group.id":             group_id,
            "session.timeout.ms":         60000,
            "max.poll.interval.ms":       60000,
            "queued.max.messages.kbytes": 1000000,
            "auto.offset.reset":          "earliest",
            "sasl.mechanisms":   mechanism,
            "security.protocol": security,
            "sasl.username":     username,
            "sasl.password":     password,
        }

        # Initialize Kafka consumer
        self.kafka_consumer = Consumer(kafkaC_settings)
        self.kafka_consumer.subscribe([self.queue_name])

        # Kafka producer settings
        kafkaP_settings = {
            'bootstrap.servers': broker,
            "sasl.mechanisms":   mechanism,
            "security.protocol": security,
            "sasl.username":     username,
            "sasl.password":     password,
        }

        # Initialize Kafka producer
        self.kafka_producer = Producer(kafkaP_settings)

    def receive_message(self) -> list[dict]:
        """ Receives message from the Kafka topic.

        """

        # Poll for messages from the Kafka consumer
        msg = self.kafka_consumer.poll(timeout=3.0)

        # If no message is received, return an empty list
        if msg is None:
            return []

        # Otherwise, return the received message
        return json.loads(msg.value())

    def delivery_callback(self, err, msg):
        """ Callback function to handle message delivery.

        """

        # If there's an error, write it to stderr
        if err:
            sys.stderr.write('%% Message failed delivery: %s\n' % err)
        else:
            # Otherwise, write the delivery confirmation
            sys.stderr.write('%% Message delivered to %s [%d] @ %d\n' %
                             (msg.topic(), msg.partition(), msg.offset()))

    def send_message(self, message: str):
        """ Sends a message to the Kafka topic.

        """

        try:
            # Produce the message to the Kafka topic
            self.kafka_producer.produce(
                'kcloud-analysis-queue', message, callback=self.delivery_callback)

            # Poll for events from the Kafka producer
            self.kafka_producer.poll(0)

        except BufferError as e:
            # If there's a buffer error, print it to stderr
            print(e, file=sys.stderr)
            # Poll for events from the Kafka producer
            self.kafka_producer.poll(1)

    def close(self) -> bool:
        """ Closes the connection to Kafka.

        """

        # Close the Kafka consumer and producer, and flush the producer's messages
        self.kafka_consumer.close()
        self.kafka_producer.flush()
        self.kafka_producer.close()

        return True
