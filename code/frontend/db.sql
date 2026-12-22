-- Drop the database if it exists
DROP DATABASE IF EXISTS Multilabel_Remote;

-- Create a new database
CREATE DATABASE Multilabel_Remote;

-- Use the newly created database
USE Multilabel_Remote;


-- Create the users table
CREATE TABLE users (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(50),
    email VARCHAR(50),
    password VARCHAR(50)
);
